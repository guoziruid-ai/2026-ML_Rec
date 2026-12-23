from __future__ import annotations

import math

import torch
import torch.nn as nn


class SideFeatureEncoder(nn.Module):
    """Encode metadata/context fields and expose field-wise tensors for NFM."""

    def __init__(self, cardinalities: dict[str, int], genre_dim: int = 16, day_dim: int = 8,
                 preprocessing: dict | None = None):
        super().__init__()
        cfg = preprocessing or {}
        self.categorical_encoding = cfg.get("categorical_encoding", "embedding")
        self.year_encoding = cfg.get("year_encoding", "embedding")
        self.genre_encoding = cfg.get("genre_encoding", "projection")
        self.cardinalities = cardinalities
        if self.categorical_encoding == "embedding":
            self.gender = nn.Embedding(cardinalities["gender"], 2, padding_idx=0)
            self.age_group = nn.Embedding(cardinalities["age_group"], 4, padding_idx=0)
            self.occupation = nn.Embedding(cardinalities["occupation"], 8, padding_idx=0)
            categorical_dims = {"gender": 2, "age_group": 4, "occupation": 8}
        elif self.categorical_encoding == "onehot":
            categorical_dims = {
                name: cardinalities[name] - 1
                for name in ("gender", "age_group", "occupation")
            }
        else:
            raise ValueError("Invalid categorical_encoding")

        if self.year_encoding in ("embedding", "both", "year_decade"):
            self.year = nn.Embedding(cardinalities["year"], 8, padding_idx=0)
        if self.year_encoding == "decade_embedding":
            self.decade = nn.Embedding(cardinalities["decade"], 8, padding_idx=0)
        year_dim = {
            "embedding": 8, "numeric": 1, "both": 9, "none": 0,
            "onehot": cardinalities["year"] - 1,
            "decade": cardinalities.get("decade", 1) - 1,
            "decade_embedding": 8,
            "year_decade": 8 + cardinalities.get("decade", 1) - 1,
        }[self.year_encoding]

        if self.genre_encoding == "projection":
            self.genres = nn.Linear(cardinalities["genres"], genre_dim, bias=False)
        elif self.genre_encoding == "direct":
            genre_dim = cardinalities["genres"]
        else:
            raise ValueError("Invalid genre_encoding")

        self.day = nn.Sequential(nn.Linear(1, day_dim), nn.ReLU())
        self.history_dim = cardinalities.get("history", 0)
        self.field_dims = {
            **categorical_dims,
            **({"year": year_dim} if year_dim > 0 else {}),
            "genres": genre_dim,
            "day": day_dim,
            **({"history": self.history_dim} if self.history_dim > 0 else {}),
        }
        self.output_dim = sum(self.field_dims.values())

    def forward_fields(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        fields: dict[str, torch.Tensor] = {}
        for name in ("gender", "age_group", "occupation"):
            ids = batch[name].long()
            if self.categorical_encoding == "onehot":
                # Index zero is UNK; drop its column so UNK is all zeros.
                fields[name] = torch.nn.functional.one_hot(
                    ids, self.cardinalities[name]
                )[:, 1:].float()
            else:
                fields[name] = getattr(self, name)(ids)

        year_parts = []
        if self.year_encoding in ("embedding", "both", "year_decade"):
            year_parts.append(self.year(batch["year"].long()))
        if self.year_encoding in ("numeric", "both"):
            year_parts.append(batch["year_numeric"].float())
        if self.year_encoding == "onehot":
            year_parts.append(torch.nn.functional.one_hot(
                batch["year"].long(), self.cardinalities["year"]
            )[:, 1:].float())
        if self.year_encoding in ("decade", "year_decade"):
            year_parts.append(torch.nn.functional.one_hot(
                batch["decade"].long(), self.cardinalities["decade"]
            )[:, 1:].float())
        if self.year_encoding == "decade_embedding":
            year_parts.append(self.decade(batch["decade"].long()))
        if year_parts:
            fields["year"] = year_parts[0] if len(year_parts) == 1 else torch.cat(year_parts, dim=-1)

        genres = batch["genres"].float()
        fields["genres"] = self.genres(genres) if self.genre_encoding == "projection" else genres
        fields["day"] = self.day(batch["day"].float())
        if self.history_dim:
            fields["history"] = batch["history"].float()
        return fields

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(list(self.forward_fields(batch).values()), dim=-1)


class HybridNeuMF(nn.Module):
    """Explicit-rating recommender with MF, residual, NFM and temporal-bias variants."""

    ARCHITECTURES = (
        "neumf", "shared_neumf", "mf_residual", "gated_mf_residual",
        "nfm_bi_residual", "mf_only",
    )

    def __init__(
        self,
        cardinalities: dict[str, int],
        embedding_dim: int = 32,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.2,
        global_mean: float = 3.6,
        id_dropout: float = 0.0,
        preprocessing: dict | None = None,
        architecture: str = "neumf",
        output_mode: str = "linear",
        embedding_init_std: float = 0.02,
        temporal_bias: dict | None = None,
    ):
        super().__init__()
        self.id_dropout = float(id_dropout)
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        if output_mode not in ("linear", "sigmoid"):
            raise ValueError(f"Unknown output_mode: {output_mode}")
        if not hidden_dims and architecture != "mf_only":
            raise ValueError("hidden_dims must not be empty for residual architectures")
        self.architecture = architecture
        self.output_mode = output_mode
        self.embedding_init_std = float(embedding_init_std)
        if not math.isfinite(self.embedding_init_std) or self.embedding_init_std <= 0:
            raise ValueError("embedding_init_std must be finite and positive")
        if not math.isfinite(global_mean) or not 1 <= global_mean <= 5:
            raise ValueError("global_mean must be in [1, 5]")
        if output_mode == "sigmoid" and not 1 < global_mean < 5:
            raise ValueError("Calibrated sigmoid requires global_mean strictly inside (1, 5)")

        cfg = preprocessing or {}
        id_mode = cfg.get("id_mode", "both")
        self.use_user = id_mode in ("both", "user")
        self.use_item = id_mode in ("both", "item")
        self.use_gmf = self.use_user and self.use_item
        if architecture != "neumf" and not self.use_gmf:
            raise ValueError("Shared/MF-residual architectures require id_mode=both")
        self.independent_gmf = self.use_gmf and architecture == "neumf"
        self.use_side = cfg.get("side_mode", "all") == "all" and architecture != "mf_only"
        if not (self.use_user or self.use_item or self.use_side):
            raise ValueError("No features enabled")
        if architecture == "nfm_bi_residual" and not self.use_side:
            raise ValueError("nfm_bi_residual requires side_mode=all")

        self.side_encoder = SideFeatureEncoder(cardinalities, preprocessing=preprocessing) if self.use_side else None
        self.user_gmf = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0) if self.independent_gmf else None
        self.item_gmf = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0) if self.independent_gmf else None
        self.user_mlp = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0) if self.use_user else None
        self.item_mlp = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0) if self.use_item else None
        self.user_bias = nn.Embedding(cardinalities["user_id"], 1, padding_idx=0) if self.use_user else None
        self.item_bias = nn.Embedding(cardinalities["item_id"], 1, padding_idx=0) if self.use_item else None

        self.nfm_projections = nn.ModuleDict()
        if architecture == "mf_only":
            self.mlp = None
            self.output = None
        elif architecture == "nfm_bi_residual":
            for name, dim in self.side_encoder.field_dims.items():
                self.nfm_projections[name] = nn.Linear(dim, embedding_dim, bias=False)
            self.mlp = self._make_mlp(embedding_dim, hidden_dims, dropout)
            self.output = nn.Linear(hidden_dims[-1], 1)
        else:
            side_dim = self.side_encoder.output_dim if self.use_side else 0
            mlp_input_dim = (int(self.use_user) + int(self.use_item)) * embedding_dim + side_dim
            self.mlp = self._make_mlp(mlp_input_dim, hidden_dims, dropout)
            output_dim = hidden_dims[-1]
            if architecture in ("neumf", "shared_neumf") and self.use_gmf:
                output_dim += embedding_dim
            self.output = nn.Linear(output_dim, 1)

        self.gate = nn.Linear(mlp_input_dim, 1) if architecture == "gated_mf_residual" else None

        temporal_cfg = dict(temporal_bias or {})
        self.temporal_bias_config = temporal_cfg
        self.temporal_enabled = bool(temporal_cfg.get("enabled", False))
        self.temporal_num_bins = int(temporal_cfg.get("num_bins", 12))
        if self.temporal_enabled:
            if self.temporal_num_bins < 1:
                raise ValueError("temporal_bias.num_bins must be >= 1")
            self.global_time_bias = nn.Embedding(self.temporal_num_bins, 1)
            self.user_drift = nn.Embedding(cardinalities["user_id"], 1, padding_idx=0)
            self.item_time_bias = nn.Embedding(cardinalities["item_id"], self.temporal_num_bins, padding_idx=0)
        else:
            self.global_time_bias = None
            self.user_drift = None
            self.item_time_bias = None

        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))
        self.reset_parameters()

    @staticmethod
    def _make_mlp(input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> nn.Sequential:
        layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = out_dim
        return nn.Sequential(*layers)

    def reset_parameters(self):
        id_tables = (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                std = self.embedding_init_std if any(module is table for table in id_tables) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        if self.use_user:
            nn.init.zeros_(self.user_bias.weight)
        if self.use_item:
            nn.init.zeros_(self.item_bias.weight)
        if self.output is not None:
            output_std = 0.01 if self.architecture == "mf_residual" else 0.005
            nn.init.normal_(self.output.weight, mean=0.0, std=output_std)
            nn.init.zeros_(self.output.bias)
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, float(self.temporal_bias_config.get("gate_init_bias", -2.0)))
        if self.temporal_enabled:
            nn.init.zeros_(self.global_time_bias.weight)
            nn.init.zeros_(self.user_drift.weight)
            nn.init.zeros_(self.item_time_bias.weight)

    @staticmethod
    def _drop_ids(ids: torch.Tensor, p: float) -> torch.Tensor:
        if p <= 0.0:
            return ids
        mask = torch.rand(ids.shape, device=ids.device) < p
        return ids.masked_fill(mask, 0)

    def id_l2_penalties(self, batch: dict[str, torch.Tensor]):
        """Frequency-weighted per-interaction L2 for ID factors and static biases."""
        user = batch["user_id"].long()
        item = batch["item_id"].long()
        if self.independent_gmf:
            return (
                (self.user_gmf(user).square().sum(-1) + self.item_gmf(item).square().sum(-1)
                 + self.user_mlp(user).square().sum(-1) + self.item_mlp(item).square().sum(-1)).mean(),
                (self.user_bias(user).square().sum(-1) + self.item_bias(item).square().sum(-1)).mean(),
            )
        embedding = self.global_mean.new_zeros(())
        bias = self.global_mean.new_zeros(())
        for module, ids in ((self.user_gmf, user), (self.item_gmf, item),
                            (self.user_mlp, user), (self.item_mlp, item)):
            if module is not None:
                embedding = embedding + module(ids).square().sum(dim=-1).mean()
        for module, ids in ((self.user_bias, user), (self.item_bias, item)):
            if module is not None:
                bias = bias + module(ids).square().sum(dim=-1).mean()
        return embedding, bias

    def temporal_l2_penalty(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.temporal_enabled:
            return self.global_mean.new_zeros(())
        user = batch["user_id"].long()
        item = batch["item_id"].long()
        bucket = batch["time_bucket"].long().clamp(0, self.temporal_num_bins - 1)
        user_term = self.user_drift(user).square().mean()
        item_values = self.item_time_bias(item).gather(1, bucket.view(-1, 1))
        item_term = item_values.square().mean()
        global_term = self.global_time_bias(bucket).square().mean()
        return user_term + item_term + global_term

    def _temporal_offset(self, batch, user, item):
        if not self.temporal_enabled:
            return self.global_mean.new_zeros(user.shape[0])
        bucket = batch["time_bucket"].long().clamp(0, self.temporal_num_bins - 1)
        dev = batch["user_day_dev"].float().view(-1)
        global_bias = self.global_time_bias(bucket).squeeze(-1)
        user_drift = self.user_drift(user).squeeze(-1) * dev
        item_bias = self.item_time_bias(item).gather(1, bucket.view(-1, 1)).squeeze(-1)
        return global_bias + user_drift + item_bias

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        raw_user = batch["user_id"].long()
        raw_item = batch["item_id"].long()
        user, item = raw_user, raw_item
        if self.training and self.id_dropout > 0:
            user = self._drop_ids(user, self.id_dropout)
            item = self._drop_ids(item, self.id_dropout)

        prediction = self.global_mean
        if self.use_user:
            prediction = prediction + self.user_bias(user).squeeze(-1)
        if self.use_item:
            prediction = prediction + self.item_bias(item).squeeze(-1)
        prediction = prediction + self._temporal_offset(batch, user, item)

        user_factor = self.user_mlp(user) if self.use_user else None
        item_factor = self.item_mlp(item) if self.use_item else None
        mf_score = (user_factor * item_factor).sum(dim=-1) if self.use_gmf else 0.0

        if self.architecture == "mf_only":
            return self.transform_rating(prediction + mf_score)

        if self.architecture == "nfm_bi_residual":
            side_fields = self.side_encoder.forward_fields(batch)
            fields = [user_factor, item_factor]
            fields.extend(self.nfm_projections[name](value) for name, value in side_fields.items())
            stacked = torch.stack(fields, dim=1)
            summed = stacked.sum(dim=1)
            bi_interaction = 0.5 * (summed.square() - stacked.square().sum(dim=1))
            # The explicit MF backbone already models the user-ID/item-ID pair.
            # Remove that one pair from the NFM residual to focus on ID-side and
            # side-side interactions instead of counting the MF term twice.
            bi_interaction = bi_interaction - user_factor * item_factor
            residual = self.output(self.mlp(bi_interaction)).squeeze(-1)
            return self.transform_rating(prediction + mf_score + residual)

        parts = []
        if self.use_user:
            parts.append(user_factor)
        if self.use_item:
            parts.append(item_factor)
        if self.use_side:
            parts.append(self.side_encoder(batch))
        mlp_input = torch.cat(parts, dim=-1)
        mlp_output = self.mlp(mlp_input)

        if self.independent_gmf:
            interaction = torch.cat([self.user_gmf(user) * self.item_gmf(item), mlp_output], dim=-1)
            residual = self.output(interaction).squeeze(-1)
            prediction = prediction + residual
        elif self.architecture == "shared_neumf":
            interaction = torch.cat([user_factor * item_factor, mlp_output], dim=-1)
            prediction = prediction + self.output(interaction).squeeze(-1)
        elif self.architecture == "gated_mf_residual":
            gate = torch.sigmoid(self.gate(mlp_input).squeeze(-1))
            residual = gate * self.output(mlp_output).squeeze(-1)
            prediction = prediction + mf_score + residual
        else:  # mf_residual
            residual = self.output(mlp_output).squeeze(-1)
            prediction = prediction + residual + mf_score
        return self.transform_rating(prediction)

    def transform_rating(self, raw_prediction: torch.Tensor) -> torch.Tensor:
        """Map raw scores to ratings, preserving mean and local slope at initialization."""
        if self.output_mode == "linear":
            return raw_prediction
        p0 = ((self.global_mean - 1.0) / 4.0).clamp(1e-6, 1.0 - 1e-6)
        z0 = torch.logit(p0)
        scale = 4.0 * p0 * (1.0 - p0)
        return 1.0 + 4.0 * torch.sigmoid(z0 + (raw_prediction - self.global_mean) / scale)
