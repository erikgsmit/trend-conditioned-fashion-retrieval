"""
One place for everything GCP

Every script should get its paths from here instead of hard-coding
"data/raw/..." so the same code runs on the VM and on a laptop.

Usage:

    from src.gcp import GCPConfig

    cfg = GCPConfig.from_yaml()                        # configs/gcp.yaml
    cfg.uri("raw", "articles.csv")                     # gs://<bucket>/data/raw/articles.csv
    cfg.table("transactions_labeled")                  # <project>.<dataset>.transactions_labeled

    df = cfg.read_table("articles")                    # BigQuery table -> DataFrame
    cfg.write_table(df, "article_trend_annotations")   # DataFrame -> BigQuery table

    with cfg.open(cfg.uri("processed", "x.npy"), "rb") as f:   # bucket file
        x = np.load(f)

Check that the config and your credentials work:

    python -m src.gcp
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Optional

warnings.filterwarnings("ignore", category=FutureWarning, module="google")
warnings.filterwarnings(
    "ignore", message="Your application has authenticated using end user credentials"
)

import yaml
from google.cloud import bigquery, storage

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gcp.yaml"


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
    """

    project_id: str
    bucket: str
    bigquery_dataset: str
    bigquery_location: str
    prefixes: dict

    @classmethod
    def from_yaml(cls) -> "GCPConfig":
        """
        Load the config from configs/gcp.yaml. A missing or misspelled key
        raises a TypeError naming it.

        Returns:
            The GCPConfig.
        """
        with open(CONFIG_PATH) as f:
            return cls(**yaml.safe_load(f)["gcp"])

    def uri(self, kind: str, *parts: str) -> str:
        """
        Build a gs:// URI inside one of the bucket's top-level folders.

        Arguments:
            kind: One of the keys in `prefixes` ("raw", "processed", ...).
            parts: Path segments below that folder.
        Returns:
            e.g. uri("processed", "training", "train.npz")
            -> "gs://<bucket>/data/processed/training/train.npz"
        """
        if kind not in self.prefixes:
            raise KeyError(
                f"unknown kind {kind!r}; expected one of {sorted(self.prefixes)}"
            )
        segments = [self.prefixes[kind].strip("/")] + [str(p).strip("/") for p in parts]
        return f"gs://{self.bucket}/" + "/".join(s for s in segments if s)

    def table(self, name: str) -> str:
        """
        Fully qualified BigQuery table ID.

        Arguments:
            name: Table name inside our dataset.
        Returns:
            "<project>.<dataset>.<name>"
        """
        return f"{self.project_id}.{self.bigquery_dataset}.{name}"

    def storage_client(self):
        """
        Return a Google Cloud Storage client for the project.

        Returns:
            A google.cloud.storage.Client instance.
        """
        return storage.Client(project=self.project_id)

    def bigquery_client(self):
        """
        Return a Google Cloud BigQuery client for the project.

        Returns:
            A google.cloud.bigquery.Client instance.
        """
        return bigquery.Client(project=self.project_id, location=self.bigquery_location)

    def open(self, uri: str, mode: str = "rb") -> IO:
        """
        Open a file in the bucket as a file object, streaming it without a
        local copy. Works with pandas, numpy and torch.

        Arguments:
            uri: gs:// URI of the file.
            mode: "r", "w", "rb" or "wb".
        Returns:
            A file-like object.
        """
        bucket_name, _, blob_name = uri[len("gs://") :].partition("/")
        blob = self.storage_client().bucket(bucket_name).blob(blob_name)
        if "w" in mode:
            return blob.open(mode, ignore_flush=True)
        return blob.open(mode)

    def query(self, sql: str):
        """
        Run a SQL query and return the result as a pandas DataFrame.

        Arguments:
            sql: The SQL query to run.
        Returns:
            A pandas DataFrame with the query results.
        """
        return self.bigquery_client().query(sql).to_dataframe()

    def read_table(self, name: str, columns: Optional[list[str]] = None):
        """
        Read a whole BigQuery table (or only some columns) into a DataFrame.
        For filtered reads, use query() instead.

        Arguments:
            name: Table name inside our dataset.
            columns: Columns to read. None reads all of them.
        Returns:
            A pandas DataFrame.
        """
        client = self.bigquery_client()
        table = client.get_table(self.table(name))
        schema = [f for f in table.schema if columns is None or f.name in columns]
        return client.list_rows(table, selected_fields=schema).to_dataframe()

    def write_table(self, df, name: str) -> str:
        """
        Write a DataFrame to a BigQuery table, replacing the table if it exists.

        Arguments:
            df: The pandas DataFrame.
            name: Table name inside our dataset.
        Returns:
            The fully qualified table ID.
        """
        job = self.bigquery_client().load_table_from_dataframe(
            df,
            self.table(name),
            job_config=bigquery.LoadJobConfig(
                write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
            ),
        )
        job.result()
        return self.table(name)


def check() -> bool:
    """
    Print the config and check that this machine can reach the bucket and
    the BigQuery dataset. Lists what is already there, so it also answers
    "is the raw data uploaded yet?".

    Returns:
        True if both the bucket and BigQuery dataset are reachable.
    """
    cfg = GCPConfig.from_yaml()
    print("GCP config:")
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")

    ok = True
    print(f"\nBucket gs://{cfg.bucket}/")
    try:
        client = cfg.storage_client()
        for prefix in cfg.prefixes.values():
            blobs = list(
                client.list_blobs(
                    cfg.bucket, prefix=prefix.strip("/") + "/", max_results=20
                )
            )
            names = [b.name for b in blobs if not b.name.endswith("/")]
            more = " (showing first 20)" if len(blobs) == 20 else ""
            print(f"  {prefix}/: {len(names)} file(s){more}")
            for n in names[:5]:
                print(f"    - {n}")
    except Exception as e:  # noqa: BLE001 -- report any auth/permission error plainly
        ok = False
        print(f"  FAILED: {type(e).__name__}: {e}")

    print(
        f"\nBigQuery dataset {cfg.project_id}.{cfg.bigquery_dataset} ({cfg.bigquery_location})"
    )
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
    sys.exit(0 if check() else 1)
