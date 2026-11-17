"""
Training for the Conditional Retrieval (CR) baseline: the sampled-softmax loss
with logQ correction (the paper's eq. 9) and the loop that optimises it.

Run from the repo root:

    python -m src.train --config configs/train.yaml --run cr_baseline

which trains one model and saves the best checkpoint to
gs://<bucket>/models/<run_name>/.

The extended model uses the same loop, selecting one interest vector per
positive item before computing the loss. Run it with:

    python -m src.train --config configs/train_ecr.yaml --run extended_cr
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data import (
    NO_TREND,
    SPLITS,
    CRDataset,
    DCMDataset,
    Catalog,
    Sequences,
    load_cached,
)
from src.fc_model import FeatureCrossingConfig
from src.gcp import GCPConfig
from src.model import CRModel
from src.retrieval.ecr_model import ExtendedCRModel
from src.retrieval.ecr_tower import ExtendedCRConfig, extract_max_sim_queries
from src.retrieval.scoring import score_items

CONFIG_KEY = "train"
RetrievalModel = Union[CRModel, ExtendedCRModel]


@dataclass
class TrainConfig:
    """
    Every training setting, read from configs/train.yaml.

    Attributes:
        model_type: "cr" for the baseline, "extended_cr" for DCM and trend fusion.
        model_config: Path to the YAML holding the feature-crossing architecture.
        extended_model_config: Path to the extended query-tower architecture;
            only read for extended_cr, and saved by value in checkpoints.
        use_history: Give the user tower the purchase-history field.
        use_condition: Give the user tower the trend field. Turning one of these
            off gives the user_only / trend_only variants of the comparison.
        tau: Temperature the scores are divided by before the softmax. The scores
            are cosines in [-1, 1], which leaves the softmax nearly flat; tau
            stretches them so the loss can separate a good model from a bad one.
        batch_size: Examples per step. Also sets how many in-batch negatives each
            example gets, since every other example's target is a negative for it.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Largest gradient norm allowed per step, so one odd batch cannot
            wreck a model that has trained for hours.
        epochs: Passes over the training split.
        max_steps: Stop after this many steps, whatever `epochs` says. None runs the
            full epochs; a small number gives the short run the issue asks for.
        log_every: Print the training loss every N steps.
        val_every_steps: Measure validation Recall@k every N steps. One epoch is
            ~27,000 steps at batch_size 1024, so once per epoch is too rarely.
        val_sample: Validation cases per measurement.
        val_k: Cut-off for Recall@k (12, as in the H&M Kaggle competition).
        seed: Seed for torch and numpy, so a run can be repeated.
        num_workers: DataLoader worker processes. Above 0, every worker gets its
            own copy of the Sequences arrays.
        out_dir: Folder the best checkpoint is written to while training runs.
            Gitignored, and the staging area for the bucket copy.
        upload_to_bucket: Copy the best checkpoint to gs://<bucket>/models/
            <run_name>/ once training finishes. Off for smoke runs, so that a
            throwaway run cannot overwrite a real one.
    """

    model_type: str = "cr"
    model_config: str = "configs/model.yaml"
    extended_model_config: str = "configs/ecr_model.yaml"
    use_history: bool = True
    use_condition: bool = True
    tau: float = 0.05
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    epochs: int = 2
    max_steps: Optional[int] = None
    log_every: int = 50
    val_every_steps: int = 2000
    val_sample: int = 5000
    val_k: int = 12
    seed: int = 0
    num_workers: int = 0
    out_dir: str = "checkpoints"
    upload_to_bucket: bool = True

    def __post_init__(self) -> None:
        if self.model_type not in ("cr", "extended_cr"):
            raise ValueError("model_type must be 'cr' or 'extended_cr'")
        if self.model_type == "extended_cr" and not (
            self.use_history and self.use_condition
        ):
            raise ValueError(
                "extended_cr requires use_history=true and use_condition=true; "
                "input ablations are supported by model_type='cr'"
            )
        if self.tau <= 0:
            raise ValueError(f"tau must be > 0, got {self.tau}")
        if self.grad_clip <= 0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}")
        if self.batch_size < 2:
            raise ValueError(
                f"batch_size must be >= 2, got {self.batch_size}; a batch of one "
                f"example has no in-batch negatives, so its loss is always 0"
            )
        if not (self.use_history or self.use_condition):
            raise ValueError(
                "at least one of use_history and use_condition must be True; "
                "the user tower needs at least one input field"
            )
        for name in ("epochs", "log_every", "val_every_steps", "val_sample", "val_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 or null, got {self.max_steps}")

    @classmethod
    def from_dict(cls, cfg: dict) -> "TrainConfig":
        """
        Build a config from a plain dict, rejecting unknown keys so that a typo
        in the YAML fails loudly instead of silently leaving a default in place.

        Arguments:
            cfg: Mapping of field name -> value. Missing keys keep their default.
        Returns:
            The TrainConfig.
        """
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(
                f"unknown {cls.__name__} keys: {sorted(unknown)}; "
                f"valid keys are {sorted(known)}"
            )
        return cls(**cfg)
    
    @classmethod
    def from_yaml(
        cls, path: Union[str, Path], key: Optional[str] = CONFIG_KEY
    ) -> "TrainConfig":
        """
        Load a config from a YAML file, e.g. configs/train.yaml.

        Arguments:
            path: Path to the YAML file.
            key: Top-level key holding the training settings. None reads the whole
                document as the config.
        Returns:
            The TrainConfig.
        """
        import yaml

        with open(path) as f:
            doc = yaml.safe_load(f) or {}
        if key is not None:
            if key not in doc:
                raise KeyError(f"{path} has no top-level '{key}' section")
            doc = doc[key] or {}
        return cls.from_dict(doc)

    def to_dict(self) -> dict:
        return asdict(self)


def item_log_prob(sequences: Sequences, n_catalog: int) -> np.ndarray:
    """
    Estimate log p_i, how often each catalog row is bought, from the train split.

    This is the logQ correction's p. Our in-batch negatives are other customers'
    real purchases, so an article turns up as a negative in proportion to how
    often it sells. Subtracting log p from every score takes popularity out of
    the comparison and leaves the model to learn the match instead (Yi et al.
    2019, used in the paper's eq. 9).

    Computed once per run and saved with the checkpoint, so every epoch and every
    rerun uses the same handicap and their losses stay comparable.

    Arguments:
        sequences: The purchases, from load_cached.
        n_catalog: Number of catalog rows, i.e. len(catalog.article_ids).
    Returns:
        (n_catalog,) float32 array of log p_i. Rows never bought in train count
        as one purchase, so they get the smallest probability rather than
        log 0 = -inf.
    """
    train_rows = sequences.rows[sequences.split == SPLITS.index("train")]
    counts = np.bincount(train_rows, minlength=n_catalog)
    probs = np.maximum(counts, 1) / counts.sum()
    return np.log(probs).astype("float32")


def ssm_loss(
    query: torch.Tensor,
    item: torch.Tensor,
    target: torch.Tensor,
    log_prob: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """
    Sampled-softmax loss with logQ correction over in-batch negatives: the
    paper's eq. 9, for the single query embedding of the CR baseline.

    Each example's own target is its positive, and the other examples' targets in
    the same batch are its negatives. The loss is low when every query scores its
    own target above all the others in the batch.

    For the extended model, select the interest vector that best matches each
    example's positive item. That vector then scores every item in the batch.

    Arguments:
        query: (B, d) unit-norm query vectors from the user tower.
            The extended model supplies (B, K, d) query vectors instead.
        item: (B, d) unit-norm item vectors from the item tower, one per target.
        target: (B,) catalog rows of the targets, for the log p lookup and for
            finding duplicates.
        log_prob: (n_catalog,) log p_i from item_log_prob, as a tensor on the
            same device as the vectors.
        tau: Temperature the scores are divided by. The scores are cosines in
            [-1, 1], which leaves the softmax nearly flat; tau stretches them.
    Returns:
        A scalar loss, averaged over the batch.
    """
    if query.ndim == 3:
        query = extract_max_sim_queries(query, item)

    # (B, B): row i is query i scored against every target in the batch, so the
    # correct column of row i is column i.
    logits = query @ item.T / tau

    # logQ correction. The handicap belongs to the article, and the articles are
    # the columns, so it is subtracted column-wise: a popular article has to
    # match the query better than a rare one to score as high.
    logits = logits - log_prob[target].unsqueeze(0)

    # Two customers in one batch can buy the same article. Off the diagonal that
    # cell is a correct answer being used as a wrong answer, so take it out of
    # the softmax: exp(-inf) = 0. The diagonal is the positive, so keep it.
    duplicate = target.unsqueeze(0) == target.unsqueeze(1)
    duplicate.fill_diagonal_(False)
    logits = logits.masked_fill(duplicate, float("-inf"))

    labels = torch.arange(len(target), device=logits.device)
    return F.cross_entropy(logits, labels)


def set_seed(seed: int) -> None:
    """Seed numpy and torch, so that a run can be repeated."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    """
    The device to train on: the GPU when there is one, the CPU otherwise.

    Returns:
        The torch device.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    catalog: Catalog,
    cfg: TrainConfig,
    model_cfg: FeatureCrossingConfig,
    extended_cfg: Optional[ExtendedCRConfig] = None,
) -> RetrievalModel:
    """
    Build the model that a training config describes.

    The architecture comes from model_cfg, which every run shares; the two flags
    pick the user tower's input fields and are the only thing that differs
    between cr_baseline, user_only and trend_only.

    An extended run uses model_cfg for the item tower and extended_cfg for
    the DCM and trend-conditioned query tower.

    Arguments:
        catalog: The article catalog, from load_cached.
        cfg: The training config, for the two user-tower flags.
            model_type selects the baseline or the extended model.
        model_cfg: The feature-crossing architecture, read once in train() so
            that the model and the checkpoint cannot disagree about it.
        extended_cfg: Query architecture read once by train(), or restored
            from a checkpoint. If omitted for a new extended run, read its YAML.
    Returns:
        A CRModel in its initial random state, on the CPU.
        An extended run returns an ExtendedCRModel instead.
    """
    if cfg.model_type == "extended_cr":
        if extended_cfg is None:
            extended_cfg = ExtendedCRConfig.from_yaml(cfg.extended_model_config)
        return ExtendedCRModel(catalog, model_cfg, extended_cfg)
    return CRModel(
        catalog,
        model_cfg,
        use_history=cfg.use_history,
        use_condition=cfg.use_condition,
    )


def build_dataset(sequences: Sequences, split: str, cfg: TrainConfig) -> CRDataset:
    """
    Build the purchase dataset for the selected model and split.

    Arguments:
        sequences: The purchases, from load_cached.
        split: The split to select: "train", "val" or "test".
        cfg: The training config, for the model type.
    Returns:
        A CRDataset for the baseline, or a DCMDataset for the extended model.
    """
    dataset_type = DCMDataset if cfg.model_type == "extended_cr" else CRDataset
    return dataset_type(sequences, split)


def prepare_batch(batch, device: torch.device) -> tuple[torch.Tensor, ...]:
    """
    Move a batch to the training device, using the same field order for both models.

    Arguments:
        batch: A tuple from CRDataset or a dictionary from DCMDataset,
            after DataLoader collation.
        device: Device to put the batch on.
    Returns:
        (history, history_len, target, condition) tensors on device.
        history has shape (B, MAX_HISTORY_LEN); the other tensors have shape (B,).
    """
    if isinstance(batch, dict):
        batch = (
            batch["history_ids"],
            batch["history_len"],
            batch["target_article_id"],
            batch["trend_id"],
        )
    return tuple(tensor.to(device) for tensor in batch)


def sample_val_loader(
    sequences: Sequences, catalog: Catalog, cfg: TrainConfig
) -> DataLoader:
    """
    A fixed sample of validation purchases to measure progress on.

    Only purchases that carry a trend are kept: a NO_TREND condition is not a
    question anyone asks of a trend-conditioned model, and the evaluation
    protocol (#39) gives those purchases no test case either.

    The sample is drawn once, with cfg.seed, and reused for every measurement,
    so that the numbers from different steps can be compared.

    Arguments:
        sequences: The purchases, from load_cached.
        catalog: The catalog, for the NO_TREND code.
        cfg: The training config.
    Returns:
        A DataLoader over the sample, in a fixed order.
    """
    dataset = build_dataset(sequences, "val", cfg)
    no_trend = catalog.condition_vocab.value_to_idx[NO_TREND]
    keep = np.flatnonzero(sequences.condition[dataset.indices] != no_trend)
    if len(keep) == 0:
        raise ValueError("validation split has no purchases with a trend")

    if len(keep) > cfg.val_sample:
        rng = np.random.default_rng(cfg.seed)
        keep = rng.choice(keep, size=cfg.val_sample, replace=False)

    return DataLoader(
        Subset(dataset, np.sort(keep).tolist()),
        batch_size=cfg.batch_size,
        shuffle=False,
    )


@torch.no_grad()
def encode_catalog(
    model: RetrievalModel, n_catalog: int, device: torch.device, chunk: int = 16384
) -> torch.Tensor:
    """
    Encode every real article once, so a batch of queries can be scored against
    the whole catalog with a single matrix multiply.

    Catalog row 0 is the padding article and is left out, so that it can never
    be recommended. Row j of the result is therefore catalog row j + 1.

    Arguments:
        model: The model to encode with.
        n_catalog: Number of catalog rows, i.e. len(catalog.article_ids).
        device: Device to build the vectors on.
        chunk: Articles per forward pass, to bound memory.
    Returns:
        (n_catalog - 1, output_dim) unit-norm item vectors.
    """
    rows = torch.arange(1, n_catalog, device=device)
    return torch.cat(
        [model.encode_items(rows[i : i + chunk]) for i in range(0, len(rows), chunk)]
    )


@torch.no_grad()
def validate(
    model: RetrievalModel,
    loader: DataLoader,
    n_catalog: int,
    cfg: TrainConfig,
    device: torch.device,
) -> float:
    """
    Share of the sampled validation purchases whose article the model puts in
    its top k for that customer and trend.

    This is a hit rate: every purchase is one question with one answer, so a
    customer who bought three articles in one trend counts as three questions.
    The report's Recall@12 groups them per (customer, trend) and comes from
    src/evaluate.py (#40); this is the cheap signal the loop uses to watch
    progress and to pick the best checkpoint. Swap it for #40's function once
    that is merged, so the repo has one definition of the metric.

    Arguments:
        model: The model to measure.
        loader: The fixed sample, from sample_val_loader.
        n_catalog: Number of catalog rows.
        cfg: The training config.
        device: Device to score on.
    Returns:
        The hit rate, between 0 and 1. Guessing at random scores
        val_k / n_catalog, which is 0.0001 for k = 12.
    """
    was_training = model.training
    model.eval()
    try:
        item_vectors = encode_catalog(model, n_catalog, device)
        k = min(cfg.val_k, len(item_vectors))
        hits = 0
        total = 0
        for batch in loader:
            history, history_len, target, condition = prepare_batch(batch, device)
            query = model.encode_queries(history, history_len, condition)
            # Both models use the original full-catalog topk tie behavior.
            scores = score_items(query, item_vectors)
            top = scores.topk(k, dim=-1).indices + 1
            hits += (top == target.unsqueeze(1)).any(dim=1).sum().item()
            total += len(target)
        if total == 0:
            raise ValueError("validation loader contains no examples")
        return hits / total
    finally:
        model.train(was_training)


def _checkpoint_source() -> dict:
    """Identify the code used by an ECR checkpoint, including local edits."""
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal", "--", "src", "configs"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"source_revision": None, "source_dirty": None}
    return {"source_revision": revision, "source_dirty": bool(status)}


def save_checkpoint(
    path: Path,
    model: RetrievalModel,
    cfg: TrainConfig,
    model_cfg: FeatureCrossingConfig,
    log_prob: torch.Tensor,
    run_name: str,
    step: int,
    hit: float,
    extended_cfg: Optional[ExtendedCRConfig] = None,
) -> None:
    """
    Write the weights, and everything needed to rebuild the model around them,
    to one local file.

    Called on every improvement, from inside the training loop, so it stays off
    the network; upload_checkpoint copies the winner to the bucket once at the
    end.

    Arguments:
        path: File to write, e.g. checkpoints/cr_baseline.pt.
        model: The model whose weights to save.
        cfg: The training config, so that a reload knows which fields the user
            tower was built with.
        model_cfg: The architecture the weights belong to, stored by value so
            you can rebuild the model from the checkpoint alone even if
            configs/model.yaml changes afterwards.
        log_prob: The logQ handicap this run used, so that a rerun's loss stays
            comparable even if the table behind the counts is rebuilt.
        run_name: The run this checkpoint belongs to.
        step: The step it was measured at.
        hit: The validation score that made it the best one so far.
        extended_cfg: The extended query architecture used to build the model.
            ECR checkpoints also record the source Git commit and whether
            source/configuration files have uncommitted changes.
    """
    if cfg.model_type == "extended_cr" and extended_cfg is None:
        raise ValueError("extended_cr checkpoints require the query architecture")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": cfg.to_dict(),
        "model": model_cfg.to_dict(),
        "extended_cr": extended_cfg.to_dict() if extended_cfg is not None else None,
        "log_prob": log_prob.cpu(),
        "run_name": run_name,
        "step": step,
        "val_hit_at_k": hit,
    }
    if cfg.model_type == "extended_cr":
        checkpoint.update(_checkpoint_source())
    torch.save(checkpoint, path)


def load_checkpoint(
    source: Union[str, Path, BinaryIO],
    catalog: Catalog,
    device: Union[str, torch.device] = "cpu",
) -> RetrievalModel:
    """
    Rebuild a trained model from the architecture and weights in its checkpoint.

    The same catalog and vocabularies used during training must be supplied.
    No architecture YAML or cloud access is needed. Baseline checkpoints made
    before model_type was added default to CRModel.

    Arguments:
        source: The local checkpoint path or an open binary file object.
        catalog: The catalog the model was trained with, from load_cached.
        device: Device to put the model on. Defaults to the CPU.
    Returns:
        The model with its trained weights, in evaluation mode.
    """
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(checkpoint["config"])
    model_cfg = FeatureCrossingConfig.from_dict(checkpoint["model"])
    extended_cfg = None
    if cfg.model_type == "extended_cr":
        if checkpoint.get("extended_cr") is None:
            raise ValueError("extended_cr checkpoint is missing its query architecture")
        if checkpoint["extended_cr"].get("dcm_type") != "paper":
            raise ValueError(
                "Old DCM checkpoint: load it with the Git commit used to train the old model. "
                "This branch loads feature-based paper DCM checkpoints."
            )
        extended_cfg = ExtendedCRConfig.from_dict(checkpoint["extended_cr"])
    model = build_model(catalog, cfg, model_cfg, extended_cfg)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def upload_checkpoint(
    path: Path,
    cfg: TrainConfig,
    model_cfg: FeatureCrossingConfig,
    run_name: str,
    extended_cfg: Optional[ExtendedCRConfig] = None,
) -> str:
    """
    Copy the finished checkpoint to the bucket, next to a readable config.json.

    Done once, after training: the local file is already the best measured one,
    and a run that takes hours should not depend on the network at every
    measurement. config.json holds the same settings as the checkpoint itself,
    but readable without torch, so the bucket says what each run was.

    Arguments:
        path: The local checkpoint, from save_checkpoint.
        cfg: The training config, written alongside as config.json.
        model_cfg: The architecture, written into config.json alongside the
            training settings.
        run_name: Names the folder in the bucket. Reusing a name overwrites that
            run's checkpoint.
        extended_cfg: Query architecture saved alongside extended model runs.
    Returns:
        The gs:// URI of the uploaded checkpoint.
    """
    if cfg.model_type == "extended_cr" and extended_cfg is None:
        raise ValueError("extended_cr uploads require the query architecture")
    gcp = GCPConfig.from_yaml()
    model_uri = gcp.uri("models", run_name, "model.pt")

    with open(path, "rb") as local, gcp.open(model_uri, "wb") as remote:
        shutil.copyfileobj(local, remote)

    with gcp.open(gcp.uri("models", run_name, "config.json"), "w") as f:
        json.dump(
            {
                **cfg.to_dict(),
                "model": model_cfg.to_dict(),
                "extended_cr": extended_cfg.to_dict() if extended_cfg is not None else None,
            },
            f,
            indent=2,
        )

    return model_uri


def train(cfg: TrainConfig, run_name: str) -> None:
    """
    Train one model on the train split, printing the loss as it goes.

    Arguments:
        cfg: The training config.
        run_name: Names the run in the log, and its folder in the bucket.
    """
    set_seed(cfg.seed)
    device = pick_device()

    catalog, sequences = load_cached(GCPConfig.from_yaml())
    dataset = build_dataset(sequences, "train", cfg)
    if len(dataset) < cfg.batch_size:
        raise ValueError(
            f"train split has {len(dataset)} examples, fewer than batch_size="
            f"{cfg.batch_size}; drop_last would produce no training batches"
        )
    val_loader = sample_val_loader(sequences, catalog, cfg)
    log_prob = torch.from_numpy(
        item_log_prob(sequences, len(catalog.article_ids))
    ).to(device)

    model_cfg = FeatureCrossingConfig.from_yaml(cfg.model_config)
    extended_cfg = (
        ExtendedCRConfig.from_yaml(cfg.extended_model_config)
        if cfg.model_type == "extended_cr"
        else None
    )
    model = build_model(catalog, cfg, model_cfg, extended_cfg).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,     # a fresh mix every epoch, so the negatives differ too
        drop_last=True,   # a last batch of one example would have no negatives
        num_workers=cfg.num_workers,
    )
    print(
        f"\nrun {run_name} ({cfg.model_type}) on {device}: "
        f"{len(loader):,} steps per epoch"
    )
    print(f"validating on {len(val_loader.dataset):,} purchases with a trend")

    best = -1.0
    ckpt_path = Path(cfg.out_dir) / f"{run_name}.pt"

    step = 0
    stop = False
    for epoch in range(cfg.epochs):
        model.train()
        for batch in loader:
            history, history_len, target, condition = prepare_batch(batch, device)

            item = model.encode_items(target)
            query = model.encode_queries(history, history_len, condition)

            loss = ssm_loss(query, item, target, log_prob, cfg.tau)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at step {step}")

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            optimiser.step()

            if step % cfg.log_every == 0:
                print(f"  epoch {epoch} step {step:>7,} loss {loss.item():.4f}")
            if step % cfg.val_every_steps == 0:
                hit = validate(model, val_loader, len(catalog.article_ids), cfg, device)
                mark = ""
                if hit > best:
                    best = hit
                    save_checkpoint(
                        ckpt_path, model, cfg, model_cfg, log_prob, run_name, step, hit,
                        extended_cfg=extended_cfg,
                    )
                    mark = "  <- best, saved"
                print(f"  epoch {epoch} step {step:>7,} hit@{cfg.val_k} {hit:.4f}{mark}")
            step += 1
            if cfg.max_steps is not None and step >= cfg.max_steps:
                stop = True
                break
        if stop:
            break

    hit = validate(model, val_loader, len(catalog.article_ids), cfg, device)
    if hit > best:
        best = hit
        save_checkpoint(
            ckpt_path, model, cfg, model_cfg, log_prob, run_name, step, hit,
            extended_cfg=extended_cfg,
        )
    print(f"finished after {step:,} steps: hit@{cfg.val_k} {hit:.4f}, best {best:.4f}")
    print(f"best checkpoint: {ckpt_path}")
    if cfg.upload_to_bucket:
        uri = upload_checkpoint(ckpt_path, cfg, model_cfg, run_name, extended_cfg)
        print(f"uploaded to {uri}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CR or extended CR model.")
    parser.add_argument(
        "--config", default="configs/train.yaml", help="training config YAML"
    )
    parser.add_argument(
        "--run",
        default="cr_baseline",
        help="run name; names the checkpoint folder in the bucket",
    )
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    print(f"run: {args.run}")
    for key, value in cfg.to_dict().items():
        print(f"  {key}: {value}")
    train(cfg, args.run)


if __name__ == "__main__":
    main()
