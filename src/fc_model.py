
#################################### INTRODUCTION ####################################
"""

Both towers in the paper's retrieval model share this architecture: it is the
block that takes a tower's raw input features and mixes them into one
representation before the tower's final projection.

The parallel submodules in each hierarchy are summed and fed to the next:

    1st hierarchy:  2-layer Transformer encoder (256 hidden dims, 4 heads)
                    ‖ 2-layer MLP (1024 hidden dims)
    2nd hierarchy:  4-block parallel MaskNet (128 hidden dims, 0.5 proj. ratio)
                    ‖ 2-layer MLP (1024 hidden dims)

There is one shared representation with two views:

    fields  (B, num_fields, field_dim)   <- what the Transformer sees
    concat  (B, num_fields * field_dim)  <- what MaskNet and the MLPs see

which are the same numbers just reshaped. Everything inside the block keeps the
width `num_fields * field_dim` so the parallel branches can be summed.

Usage:

    from src.model import FeatureCrossing, FeatureCrossingConfig

    cfg = FeatureCrossingConfig.from_yaml("configs/model.yaml")

    # one field per input feature (e.g. 6 article attribute embeddings of 32 dims)
    cross = FeatureCrossing([32] * 6, cfg)
    out = cross([e1, e2, e3, e4, e5, e6])      # (B, cross.output_dim)

    # or one concatenated vector, split into `num_fields` fields
    cross = FeatureCrossing(192, cfg, num_fields=6)
    out = cross(x)                              # (B, cross.output_dim)

    # or fields that are already projected, e.g. from FieldEmbedding
    cross = FeatureCrossing(None, cfg, num_fields=6)
    out = cross(fields)                         # fields: (B, 6, field_dim)

Run `python -m src.model` for a shape/parameter-count test.
"""

############################################################################################################

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

CONFIG_KEY = "feature_crossing"

#################################### SETTINGS ####################################

@dataclass
class FeatureCrossingConfig:
    """
    Every architectural view of the feature-crossing module.

    Attributes:
        field_dim: Width of one feature field. This is also the Transformer's
            model dimension, i.e. the paper's "256 hidden dims". Must be
            divisible by num_heads.
        num_fields: Number of feature fields, used only when the module is built
            from a single concatenated input dim. Ignored when a per-feature list
            of input dims is given (then there is one field per input feature).
        num_heads: Attention heads in the Transformer encoder (paper: 4).
        transformer_layers: Encoder layers in the Transformer (paper: 2).
        transformer_ff_dim: Width of the Transformer's own feed-forward layer.
            None means 4 * field_dim, the usual convention.
        mlp_hidden_dim: Hidden width of the MLP that runs in parallel in *both*
            hierarchies (paper: 1024).
        mlp_layers: Layers in that MLP (paper: 2, i.e. one hidden layer).
        masknet_blocks: Parallel MaskBlocks in the MaskNet (paper: 4).
        masknet_hidden_dim: Output width of each MaskBlock (paper: 128).
        masknet_projection_ratio: Size of a MaskBlock's mask-aggregation layer
            relative to its input (paper: 0.5).
        dropout: Dropout used in the Transformer and the MLPs. Not in the paper;
            0.0 keeps it out of the graph.
        output_dim: If set, a final Linear projects the crossed vector to this
            width. None leaves it at num_fields * field_dim.
        residual: If True, each hierarchy adds its input to its output. CR's
            Appendix A does not mention it, but DHEN's own layer equation is
            X_{n+1} = Norm(Ensemble_i(X_n) + ShortCut(X_n)) -- so this is DHEN's
            ShortCut term. Off by default so the default matches CR's text.
        hierarchy_norm: If True, LayerNorm after each hierarchy's sum. This is
            the Norm term of the same DHEN equation, likewise absent from CR's
            description. Off by default; setting both this and residual makes
            each hierarchy match DHEN's published layer exactly.
    """

    field_dim: int = 256
    num_fields: Optional[int] = None
    num_heads: int = 4
    transformer_layers: int = 2
    transformer_ff_dim: Optional[int] = None
    mlp_hidden_dim: int = 1024
    mlp_layers: int = 2
    masknet_blocks: int = 4
    masknet_hidden_dim: int = 128
    masknet_projection_ratio: float = 0.5
    dropout: float = 0.0
    output_dim: Optional[int] = None
    residual: bool = False
    hierarchy_norm: bool = False

    def __post_init__(self) -> None:
        if self.field_dim % self.num_heads != 0:
            raise ValueError(
                f"field_dim ({self.field_dim}) must be divisible by num_heads "
                f"({self.num_heads}); the Transformer splits the field dimension "
                f"across heads."
            )
        if self.mlp_layers < 1:
            raise ValueError(f"mlp_layers must be >= 1, got {self.mlp_layers}")
        if self.masknet_blocks < 1:
            raise ValueError(f"masknet_blocks must be >= 1, got {self.masknet_blocks}")
        if not 0.0 < self.masknet_projection_ratio:
            raise ValueError(
                f"masknet_projection_ratio must be > 0, got "
                f"{self.masknet_projection_ratio}"
            )

    @classmethod
    def from_dict(cls, cfg: dict) -> "FeatureCrossingConfig":
        """
        Build a config from a plain dict, rejecting unknown keys so that a typo
        in the YAML fails loudly instead of silently leaving a default in place.

        Arguments:
            cfg: Mapping of field name -> value. Missing keys keep their default.
        Returns:
            The FeatureCrossingConfig.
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
    ) -> "FeatureCrossingConfig":
        """
        Load a config from a YAML file, e.g. configs/model.yaml.

        Arguments:
            path: Path to the YAML file.
            key: Top-level key holding the feature-crossing settings. None reads
                the whole document as the config.
        Returns:
            The FeatureCrossingConfig.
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

############################################################################################################

#################################### MLP BRANCH ####################################


def _mlp(
    in_dim: int, out_dim: int, hidden_dim: int, num_layers: int, dropout: float
) -> nn.Sequential:
    """
    Linear(384 → 256)  →  ReLU  →  Linear(256 → 384)
    The plain MLP that runs in parallel with the Transformer / MaskNet in each
    hierarchy. num_layers counts Linear layers, so the paper's "2-layer MLP
    (1024 hidden dims)" is num_layers=2, hidden_dim=1024: one hidden layer of
    1024 followed by the output projection.

    Arguments:
        in_dim: Input width.
        out_dim: Output width.
        hidden_dim: Width of each hidden layer.
        num_layers: Number of Linear layers (>= 1).
        dropout: Dropout applied after each hidden activation.
    Returns:
        The MLP as an nn.Sequential.
    """
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(num_layers - 1):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)

#################################### TRANSFORMER (MIXER 1A) ####################################

class TransformerCross(nn.Module):
    """
    Field-wise feature interaction: self-attention over the feature fields, so
    every field can attend to every other field. This is the only submodule that
    sees the fields as a sequence -- it is why the inputs are projected to equal
    dimensions in the first place.

    Takes (B, num_fields, field_dim) and returns the flattened
    (B, num_fields * field_dim) so its output can be summed with the MLP's.
    """

    def __init__(self, config: FeatureCrossingConfig):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=config.field_dim, # width of one field (64)
            nhead=config.num_heads, # four "looks" in parallell
            dim_feedforward=config.transformer_ff_dim or 4 * config.field_dim,
            dropout=config.dropout,
            batch_first=True,
            # Pre-norm: trains stably without a learning-rate warmup
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config.transformer_layers, enable_nested_tensor=False
        )

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        return self.encoder(fields).flatten(start_dim=1)

#################################### MASKBLOCK ####################################

class MaskBlock(nn.Module):
    """
    One MaskBlock from MaskNet (Wang, She & Zhang 2021, arXiv:2102.07619), in
    its "on the feature embedding" form. Following that paper's equations:

        V_mask   = W_d2( ReLU( W_d1 V_emb + b_d1 ) ) + b_d2
        V_masked = V_mask (*) LN_EMB(V_emb)
        V_output = ReLU( LN( W_i V_masked ) )

    Note where the two LayerNorms sit: the mask is computed from the *raw*
    input, but multiplied into the *normalised* input; and in the feed-forward,
    normalisation comes before the non-linearity, which that paper applies
    consistently.
    """

    def __init__(self, in_dim: int, hidden_dim: int, projection_ratio: float):
        super().__init__()
        aggregation_dim = max(1, round(in_dim * projection_ratio))
        self.mask = nn.Sequential(
            nn.Linear(in_dim, aggregation_dim), # 384 → 192
            nn.ReLU(), 
            nn.Linear(aggregation_dim, in_dim), # 192 → 384
        )
        self.norm_emb = nn.LayerNorm(in_dim)  # LN_EMB
        self.hidden = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # mask from the raw input, applied to the normalised input
        return self.act(self.norm(self.hidden(self.mask(x) * self.norm_emb(x))))


class ParallelMaskNet(nn.Module):
    """
    The parallel MaskNet: `masknet_blocks` MaskBlocks all reading the same
    concatenated feature vector, their outputs concatenated and projected back to
    the module width so the result can be summed with the MLP branch.
    """

    def __init__(self, in_dim: int, out_dim: int, config: FeatureCrossingConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            MaskBlock(
                in_dim, config.masknet_hidden_dim, config.masknet_projection_ratio
            )
            for _ in range(config.masknet_blocks)
        )
        self.proj = nn.Linear(config.masknet_blocks * config.masknet_hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([block(x) for block in self.blocks], dim=-1))

#################################### The main class. Assembles everything ####################################

class FeatureCrossing(nn.Module):
    """
    The two-hierarchy feature-crossing module of Appendix A.

    Input features are first projected into `num_fields` fields of equal width
    `field_dim`. Then:

        h0      = concat(fields)                         (B, cross_dim)
        h1      = Transformer(fields) + MLP(h0)          1st hierarchy
        h2      = ParallelMaskNet(h1)  + MLP(h1)         2nd hierarchy
        output  = h2, optionally projected to output_dim

    where cross_dim = num_fields * field_dim, and every branch maps
    cross_dim -> cross_dim so the sums are well defined.

    Attributes:
        num_fields: Number of feature fields.
        cross_dim: Internal width, num_fields * field_dim.
        output_dim: Width of the returned tensor (cross_dim unless the config
            sets output_dim). Read this when sizing whatever consumes the block.
    """

    def __init__(
        self,
        in_dims: Union[int, Sequence[int], None],
        config: Optional[FeatureCrossingConfig] = None,
        num_fields: Optional[int] = None,
    ):
        """
        Arguments:
            in_dims: Either a sequence of per-feature input widths (one field per
                input feature, forward() then takes a list of tensors), or a
                single int width of one concatenated input vector (which is split
                into num_fields fields, forward() then takes one tensor).
            config: Architecture config. Defaults to the paper's values; pass
                FeatureCrossingConfig.from_yaml("configs/model.yaml") instead.
            num_fields: Number of fields to split a single concatenated input
                into. Only used when in_dims is an int; falls back to
                config.num_fields.
        """
        super().__init__()
        config = config or FeatureCrossingConfig()
        self.config = config

        if in_dims is None:
            # Pass-through
            n_fields = num_fields or config.num_fields
            if n_fields is None:
                raise ValueError(
                    "in_dims=None means the caller already produced the fields, "
                    "so the number of fields must be given via num_fields= or "
                    "config.num_fields"
                )
            if n_fields < 1:
                raise ValueError(f"num_fields must be >= 1, got {n_fields}")
            self.projections = None
            self.split_single_input = False

        elif isinstance(in_dims, int):
            n_fields = num_fields or config.num_fields
            if n_fields is None:
                raise ValueError(
                    "in_dims is a single width, so the number of fields to split "
                    "it into must be given via num_fields= or config.num_fields"
                )
            if n_fields < 1:
                raise ValueError(f"num_fields must be >= 1, got {n_fields}")
            # One projection producing all fields at once, then reshaped.
            self.projections = nn.ModuleList(
                [nn.Linear(in_dims, n_fields * config.field_dim)]
            )
            self.split_single_input = True
        else:
            in_dims = list(in_dims)
            if not in_dims:
                raise ValueError("in_dims must contain at least one input feature")
            n_fields = len(in_dims)
            # One field per input feature, each projected to the common width.
            self.projections = nn.ModuleList(
                nn.Linear(d, config.field_dim) for d in in_dims
            )
            self.split_single_input = False

        self.in_dims = in_dims
        self.num_fields = n_fields
        self.cross_dim = n_fields * config.field_dim

        # 1st hierarchy: field-wise Transformer ‖ MLP over the concatenated fields.
        self.transformer = TransformerCross(config)
        self.mlp_1 = _mlp(
            self.cross_dim,
            self.cross_dim,
            config.mlp_hidden_dim,
            config.mlp_layers,
            config.dropout,
        )

        # 2nd hierarchy: parallel MaskNet ‖ MLP, both on the concatenated vector.
        self.masknet = ParallelMaskNet(self.cross_dim, self.cross_dim, config)
        self.mlp_2 = _mlp(
            self.cross_dim,
            self.cross_dim,
            config.mlp_hidden_dim,
            config.mlp_layers,
            config.dropout,
        )

        self.norm_1 = nn.LayerNorm(self.cross_dim) if config.hierarchy_norm else None
        self.norm_2 = nn.LayerNorm(self.cross_dim) if config.hierarchy_norm else None

        self.out_proj = (
            nn.Linear(self.cross_dim, config.output_dim)
            if config.output_dim is not None
            else None
        )
        self.output_dim = config.output_dim or self.cross_dim

    def _to_fields(
        self, x: Union[torch.Tensor, Sequence[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Project the input features into equal-dimension feature fields.

        Arguments:
            x: A single (B, in_dim) tensor if the module was built from one
                concatenated width, otherwise a sequence of (B, in_dims[i])
                tensors, one per input feature.
        Returns:
            The fields, shaped (B, num_fields, field_dim).
        """
        if self.projections is None:
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    f"this FeatureCrossing was built with in_dims=None, so "
                    f"forward() expects one already-projected "
                    f"(B, {self.num_fields}, {self.config.field_dim}) tensor, "
                    f"got {type(x).__name__}"
                )
            expected = (self.num_fields, self.config.field_dim)
            if x.ndim != 3 or x.shape[1:] != torch.Size(expected):
                raise ValueError(
                    f"expected fields shaped (B, {expected[0]}, {expected[1]}), "
                    f"got {tuple(x.shape)}"
                )
            return x
        if self.split_single_input:
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    f"this FeatureCrossing was built from a single input width "
                    f"({self.in_dims}), so forward() expects one tensor, got "
                    f"{type(x).__name__}"
                )
            return self.projections[0](x).view(
                x.shape[0], self.num_fields, self.config.field_dim
            )

        if isinstance(x, torch.Tensor):
            raise TypeError(
                f"this FeatureCrossing was built from {self.num_fields} input "
                f"features, so forward() expects a sequence of "
                f"{self.num_fields} tensors, got a single tensor"
            )
        if len(x) != self.num_fields:
            raise ValueError(
                f"expected {self.num_fields} input features, got {len(x)}"
            )
        return torch.stack(
            [proj(feat) for proj, feat in zip(self.projections, x)], dim=1
        )

    def forward(
        self, x: Union[torch.Tensor, Sequence[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Cross the input features.

        Arguments:
            x: One (B, in_dim) tensor, or a sequence of per-feature tensors --
                see _to_fields.
        Returns:
            The crossed features, shaped (B, output_dim).
        """
        fields = self._to_fields(x)
        concat = fields.flatten(start_dim=1)

        h = self.transformer(fields) + self.mlp_1(concat)
        if self.config.residual:
            h = h + concat
        if self.norm_1 is not None:
            h = self.norm_1(h)

        h2 = self.masknet(h) + self.mlp_2(h)
        if self.config.residual:
            h2 = h2 + h
        if self.norm_2 is not None:
            h2 = self.norm_2(h2)

        return self.out_proj(h2) if self.out_proj is not None else h2

    def extra_repr(self) -> str:
        return (
            f"num_fields={self.num_fields}, field_dim={self.config.field_dim}, "
            f"cross_dim={self.cross_dim}, output_dim={self.output_dim}"
        )

############################################################################################################

#################################### TEST OF MODEL ####################################

def _smoke_test() -> None:
    """
    Build the module both ways, run a batch through it, and report shapes and
    parameter counts for the paper's config vs. ours. Run with
    `python -m src.model`
    """
    torch.manual_seed(0)
    batch = 8

    configs = {"paper (Appendix A)": FeatureCrossingConfig()}
    ours = Path(__file__).resolve().parents[1] / "configs" / "model.yaml"
    if ours.exists():
        configs[f"ours ({ours.name})"] = FeatureCrossingConfig.from_yaml(ours)

    for name, config in configs.items():
        # Six per-feature inputs, mirroring the six categorical article columns
        # in src/data.py's ITEM_FEATURE_COLS.
        per_feature_dims = [32, 32, 32, 32, 32, 32] 
        cross = FeatureCrossing(per_feature_dims, config)
        feats = [torch.randn(batch, d) for d in per_feature_dims]
        out = cross(feats)

        # Same config, but fed one concatenated vector split into 4 fields.
        concat_cross = FeatureCrossing(sum(per_feature_dims), config, num_fields=4)
        concat_out = concat_cross(torch.cat(feats, dim=-1))

        n_params = sum(p.numel() for p in cross.parameters())
        print(f"\n{name}")
        print(f"  field_dim={config.field_dim} heads={config.num_heads} "
              f"mlp_hidden={config.mlp_hidden_dim} "
              f"masknet={config.masknet_blocks}x{config.masknet_hidden_dim}")
        print(f"  {len(per_feature_dims)} features -> {tuple(out.shape)}  "
              f"({n_params:,} params)")
        print(f"  1 concat vector, 4 fields -> {tuple(concat_out.shape)}")

        out.sum().backward()  # confirms the whole block is differentiable
        assert all(
            p.grad is not None for p in cross.parameters() if p.requires_grad
        ), "some parameters received no gradient"
    print("\nOK: forward and backward pass work for every config.")


if __name__ == "__main__":
    _smoke_test()
