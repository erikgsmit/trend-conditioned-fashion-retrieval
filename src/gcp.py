"""
One place for everything GCP: which project, bucket and BigQuery dataset we
use, how paths inside the bucket are built, and small helpers to move data
between the bucket, BigQuery and the machine the code runs on.

Every script should get its paths from here instead of hard-coding
"data/raw/..." so the same code runs on the VM, on a laptop, and in tests.

Usage:

    from src.gcp import GCPConfig

    cfg = GCPConfig.from_yaml()                        # configs/gcp.yaml
    cfg.uri("raw", "articles.csv")                     # gs://<bucket>/raw/articles.csv
    cfg.table("transactions_labeled")                  # <project>.<dataset>.transactions_labeled

    df = cfg.read_table("articles")                    # BigQuery table -> DataFrame
    cfg.write_table(df, "article_trend_annotations")   # DataFrame -> BigQuery table

    local = cfg.download(cfg.uri("raw", "articles.csv"))   # cached local copy
    cfg.upload("data/cache/model.pt", cfg.uri("models", "cr_baseline/model.pt"))

    with cfg.open(cfg.uri("processed", "x.npy"), "rb") as f:   # stream, no copy
        x = np.load(f)

Check that the config and your credentials work:

    python -m src.gcp

The Google client libraries are imported only when a helper that needs them
is called, so loading the config (and the unit tests) works without them.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import IO, Optional, Union

CONFIG_KEY = "gcp"
PLACEHOLDER_PREFIX = "YOUR_"

# Environment variables that override the YAML, per machine.
ENV_OVERRIDES = {
    "project_id": "GCP_PROJECT",
    "bucket": "GCS_BUCKET",
    "bigquery_dataset": "BQ_DATASET",
    "bigquery_location": "BQ_LOCATION",
}

DEFAULT_PREFIXES = {
    "raw": "raw",
    "processed": "processed",
    "models": "models",
    "results": "results",
}


# Logging in on a laptop with `gcloud auth application-default login` gives
# user credentials without a "quota project", and students can't set one on the
# course project. The clients below always pass project_id explicitly, so the
# warning Google prints about it on every call is noise.
warnings.filterwarnings(
    "ignore",
    message="Your application has authenticated using end user credentials",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_config_path() -> Path:
    return project_root() / "configs" / "gcp.yaml"


def is_gcs_uri(path: Union[str, Path]) -> bool:
    return str(path).startswith("gs://")


@dataclass
class GCPConfig:
    """
    Where the project's data lives on GCP.

    Attributes:
        project_id: GCP project ID (the course-provided project).
        bucket: Cloud Storage bucket name, without "gs://".
        bigquery_dataset: BigQuery dataset holding our tables.
        bigquery_location: Location of that dataset (e.g. "EU"). BigQuery
            jobs must run in the same location as the data they read.
        prefixes: Bucket folder for each kind of file (raw, processed,
            models, results). See uri().
        local_cache_dir: Where download() stores local copies, relative to
            the repo root unless absolute.
    """

    project_id: str
    bucket: str
    bigquery_dataset: str
    bigquery_location: str = "EU"
    prefixes: dict = field(default_factory=lambda: dict(DEFAULT_PREFIXES))
    local_cache_dir: str = "data/cache"

    def __post_init__(self) -> None:
        if self.bucket.startswith("gs://"):
            raise ValueError(
                f"bucket should be the bare name, not a URI: got {self.bucket!r}"
            )
        # Fill in any prefix the YAML left out, so uri("models", ...) always works.
        self.prefixes = {**DEFAULT_PREFIXES, **(self.prefixes or {})}

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_dict(cls, cfg: dict, use_env: bool = True) -> "GCPConfig":
        """
        Build a config from a plain dict, rejecting unknown keys so a typo in
        the YAML fails loudly instead of silently being ignored.

        Arguments:
            cfg: Mapping of field name -> value.
            use_env: If True, environment variables in ENV_OVERRIDES replace
                the matching values.
        Returns:
            The GCPConfig.
        """
        cfg = dict(cfg)
        known = {f.name for f in fields(cls)}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(
                f"unknown {cls.__name__} keys: {sorted(unknown)}; "
                f"valid keys are {sorted(known)}"
            )
        if use_env:
            for key, env_var in ENV_OVERRIDES.items():
                value = os.environ.get(env_var)
                if value:
                    cfg[key] = value
        missing = [
            f.name
            for f in fields(cls)
            if f.name not in cfg
            and f.default is MISSING
            and f.default_factory is MISSING
        ]
        if missing:
            raise ValueError(f"missing required {cls.__name__} keys: {missing}")
        return cls(**cfg)

    @classmethod
    def from_yaml(
        cls,
        path: Union[str, Path, None] = None,
        key: Optional[str] = CONFIG_KEY,
        use_env: bool = True,
    ) -> "GCPConfig":
        """
        Load the config from configs/gcp.yaml (or another YAML file).

        Arguments:
            path: YAML file. None means configs/gcp.yaml in this repo.
            key: Top-level key holding the settings. None reads the whole file.
            use_env: Apply environment-variable overrides (see ENV_OVERRIDES).
        Returns:
            The GCPConfig.
        """
        import yaml

        path = Path(path) if path is not None else default_config_path()
        with open(path) as f:
            doc = yaml.safe_load(f) or {}
        if key is not None:
            if key not in doc:
                raise KeyError(f"{path} has no top-level '{key}' section")
            doc = doc[key] or {}
        return cls.from_dict(doc, use_env=use_env)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> "GCPConfig":
        """
        Raise if any value is still a "YOUR_..." placeholder. Called by every
        helper that talks to GCP, so a forgotten config fails with a clear
        message instead of a confusing 404 from Google.
        """
        unset = [
            name
            for name in ("project_id", "bucket", "bigquery_dataset")
            if not getattr(self, name) or getattr(self, name).startswith(PLACEHOLDER_PREFIX)
        ]
        if unset:
            env = ", ".join(ENV_OVERRIDES[n] for n in unset)
            raise ValueError(
                f"GCP config not filled in: {unset}. Set them in "
                f"configs/gcp.yaml or via the environment variables {env}."
            )
        return self

    # -------------------------------------------------------------------- names

    def uri(self, kind: str, *parts: str) -> str:
        """
        Build a gs:// URI inside one of the bucket's top-level folders.

        Arguments:
            kind: One of the keys in `prefixes` ("raw", "processed", ...).
            parts: Path segments below that folder.
        Returns:
            e.g. uri("processed", "training", "train.npz")
            -> "gs://<bucket>/processed/training/train.npz"
        """
        if kind not in self.prefixes:
            raise KeyError(f"unknown kind {kind!r}; expected one of {sorted(self.prefixes)}")
        segments = [self.prefixes[kind].strip("/")] + [str(p).strip("/") for p in parts]
        return f"gs://{self.bucket}/" + "/".join(s for s in segments if s)

    def table(self, name: str) -> str:
        """Fully qualified BigQuery table ID: "<project>.<dataset>.<name>"."""
        return f"{self.project_id}.{self.bigquery_dataset}.{name}"

    def cache_path(self, uri: str) -> Path:
        """
        Local path that download() uses for a gs:// URI. Mirrors the bucket
        layout, e.g. gs://b/raw/articles.csv -> data/cache/raw/articles.csv.
        """
        if not is_gcs_uri(uri):
            raise ValueError(f"not a gs:// URI: {uri!r}")
        _, _, rest = uri[len("gs://"):].partition("/")
        cache_root = Path(self.local_cache_dir)
        if not cache_root.is_absolute():
            cache_root = project_root() / cache_root
        return cache_root / rest

    # ------------------------------------------------------------------ clients

    def storage_client(self):
        from google.cloud import storage

        self.validate()
        return storage.Client(project=self.project_id)

    def bigquery_client(self):
        from google.cloud import bigquery

        self.validate()
        return bigquery.Client(project=self.project_id, location=self.bigquery_location)

    # --------------------------------------------------------------- file I/O

    def open(self, path: Union[str, Path], mode: str = "rb") -> IO:
        """
        Open a local path or a gs:// URI the same way, as a file object.
        Streams directly from/to the bucket without a local copy. Works with
        pandas, numpy and torch, e.g. `with cfg.open(uri) as f: np.load(f)`.
        """
        if is_gcs_uri(path):
            import gcsfs

            self.validate()
            fs = gcsfs.GCSFileSystem(project=self.project_id)
            return fs.open(str(path), mode)
        if "w" in mode or "a" in mode:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        return open(path, mode)

    def download(self, uri: str, local_path: Union[str, Path, None] = None,
                 force: bool = False) -> Path:
        """
        Copy one object from the bucket to local disk and return the local
        path. Skips the download if the file is already cached, so calling
        this at the top of every script is cheap.

        Arguments:
            uri: gs:// URI of the object.
            local_path: Where to save it. None means cache_path(uri).
            force: Re-download even if a cached copy exists.
        Returns:
            The local Path.
        """
        local = Path(local_path) if local_path is not None else self.cache_path(uri)
        if local.exists() and not force:
            return local
        bucket_name, _, blob_name = uri[len("gs://"):].partition("/")
        local.parent.mkdir(parents=True, exist_ok=True)
        blob = self.storage_client().bucket(bucket_name).blob(blob_name)
        blob.download_to_filename(str(local))
        return local

    def upload(self, local_path: Union[str, Path], uri: str) -> str:
        """Copy a local file to the bucket. Returns the gs:// URI."""
        if not is_gcs_uri(uri):
            raise ValueError(f"not a gs:// URI: {uri!r}")
        bucket_name, _, blob_name = uri[len("gs://"):].partition("/")
        blob = self.storage_client().bucket(bucket_name).blob(blob_name)
        blob.upload_from_filename(str(local_path))
        return uri

    # ---------------------------------------------------------------- BigQuery

    def query(self, sql: str):
        """Run a SQL query and return the result as a pandas DataFrame."""
        return self.bigquery_client().query(sql).to_dataframe()

    def read_table(self, name: str, columns: Optional[list[str]] = None):
        """
        Read a whole BigQuery table (or only some columns) into a DataFrame.
        For filtered reads, use query() instead.
        """
        client = self.bigquery_client()
        table = client.get_table(self.table(name))
        schema = [f for f in table.schema if columns is None or f.name in columns]
        return client.list_rows(table, selected_fields=schema).to_dataframe()

    def write_table(self, df, name: str, replace: bool = True) -> str:
        """
        Write a DataFrame to a BigQuery table.

        Arguments:
            df: The pandas DataFrame.
            name: Table name inside our dataset.
            replace: True overwrites the table, False appends to it.
        Returns:
            The fully qualified table ID.
        """
        from google.cloud import bigquery

        client = self.bigquery_client()
        disposition = (
            bigquery.WriteDisposition.WRITE_TRUNCATE
            if replace
            else bigquery.WriteDisposition.WRITE_APPEND
        )
        job = client.load_table_from_dataframe(
            df, self.table(name),
            job_config=bigquery.LoadJobConfig(write_disposition=disposition),
        )
        job.result()
        return self.table(name)


def check(cfg: Optional[GCPConfig] = None) -> bool:
    """
    Print the config and check that this machine can reach the bucket and
    the BigQuery dataset. Lists what is already there, so it also answers
    "is the raw data uploaded yet?". Returns True if both checks pass.
    """
    cfg = cfg or GCPConfig.from_yaml()
    print("GCP config:")
    for k, v in cfg.to_dict().items():
        print(f"  {k}: {v}")
    cfg.validate()

    ok = True
    print(f"\nBucket gs://{cfg.bucket}/")
    try:
        client = cfg.storage_client()
        for kind, prefix in cfg.prefixes.items():
            blobs = list(client.list_blobs(cfg.bucket, prefix=prefix.strip("/") + "/", max_results=20))
            names = [b.name for b in blobs if not b.name.endswith("/")]
            more = " (showing first 20)" if len(blobs) == 20 else ""
            print(f"  {prefix}/: {len(names)} file(s){more}")
            for n in names[:5]:
                print(f"    - {n}")
    except Exception as e:  # noqa: BLE001 -- report any auth/permission error plainly
        ok = False
        print(f"  FAILED: {type(e).__name__}: {e}")

    print(f"\nBigQuery dataset {cfg.project_id}.{cfg.bigquery_dataset} ({cfg.bigquery_location})")
    try:
        client = cfg.bigquery_client()
        tables = list(client.list_tables(f"{cfg.project_id}.{cfg.bigquery_dataset}"))
        print(f"  {len(tables)} table(s)")
        for t in tables:
            full = client.get_table(t.reference)
            print(f"    - {t.table_id}: {full.num_rows:,} rows")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FAILED: {type(e).__name__}: {e}")

    print("\nOK" if ok else "\nSome checks failed, see above.")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if check() else 1)
