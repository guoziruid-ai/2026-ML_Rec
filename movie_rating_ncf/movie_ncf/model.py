from __future__ import annotations

import math

import torch
import torch.nn as nn


class SideFeatureEncoder(nn.Module):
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
            categorical_dim = 14
        elif self.categorical_encoding == "onehot":
            categorical_dim = sum(cardinalities[k] - 1 for k in ("gender", "age_group", "occupation"))
        else:
            raise ValueError("Invalid categorical_encoding")
        if self.year_encoding in ("embedding", "both", "year_decade"):
            self.year = nn.Embedding(cardinalities["year"], 8, padding_idx=0)
        if self.year_encoding == "decade_embedding":
            self.decade = nn.Embedding(cardinalities["decade"], 8, padding_idx=0)
        year_dim = {"embedding": 8, "numeric": 1, "both": 9, "none": 0,
                    "onehot": cardinalities["year"]-1, "decade": cardinalities.get("decade",1)-1,
                    "decade_embedding": 8, "year_decade": 8+cardinalities.get("decade",1)-1}[self.year_encoding]
        if self.genre_encoding == "projection":
            self.genres = nn.Linear(cardinalities["genres"], genre_dim, bias=False)
        elif self.genre_encoding == "direct":
            genre_dim = cardinalities["genres"]
        else:
            raise ValueError("Invalid genre_encoding")
        self.day = nn.Sequential(nn.Linear(1, day_dim), nn.ReLU())
        self.history_dim = cardinalities.get("history", 0)
        self.output_dim = categorical_dim + year_dim + genre_dim + day_dim + self.history_dim

    def forward(self, batch):
        parts = []
        for name in ("gender", "age_group", "occupation"):
            ids = batch[name].long()
            if self.categorical_encoding == "onehot":
                # Index zero is UNK; drop its column so UNK is all zeros.
                parts.append(torch.nn.functional.one_hot(ids, self.cardinalities[name])[:, 1:].float())
            else:
                parts.append(getattr(self, name)(ids))
        if self.year_encoding in ("embedding", "both", "year_decade"):
            parts.append(self.year(batch["year"].long()))
        if self.year_encoding in ("numeric", "both"):
            parts.append(batch["year_numeric"].float())
        if self.year_encoding == "onehot":
            parts.append(torch.nn.functional.one_hot(batch["year"].long(), self.cardinalities["year"])[:, 1:].float())
        if self.year_encoding in ("decade", "year_decade"):
            parts.append(torch.nn.functional.one_hot(batch["decade"].long(), self.cardinalities["decade"])[:, 1:].float())
        if self.year_encoding == "decade_embedding":
            parts.append(self.decade(batch["decade"].long()))
        genres = batch["genres"].float()
        parts.append(self.genres(genres) if self.genre_encoding == "projection" else genres)
        parts.append(self.day(batch["day"].float()))
        if self.history_dim:
            parts.append(batch["history"].float())
        return torch.cat(parts, dim=-1)


class HybridNeuMF(nn.Module):
    """NeuMF-style explicit rating regressor with side information and biases."""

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
    ):
        super().__init__()
        self.id_dropout = float(id_dropout)
        if architecture not in ("neumf", "shared_neumf", "mf_residual"):
            raise ValueError(f"Unknown architecture: {architecture}")
        if output_mode not in ("linear", "sigmoid"):
            raise ValueError(f"Unknown output_mode: {output_mode}")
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
        self.use_side = cfg.get("side_mode", "all") == "all"
        if not (self.use_user or self.use_item or self.use_side):
            raise ValueError("No features enabled")
        self.side_encoder = SideFeatureEncoder(cardinalities, preprocessing=preprocessing) if self.use_side else None

        # GMF embeddings
        self.user_gmf = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0) if self.independent_gmf else None
        self.item_gmf = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0) if self.independent_gmf else None

        # In shared architectures these are the only ID factor tables.
        self.user_mlp = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0) if self.use_user else None
        self.item_mlp = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0) if self.use_item else None

        mlp_input_dim = (int(self.use_user) + int(self.use_item)) * embedding_dim + (self.side_encoder.output_dim if self.use_side else 0)
        layers: list[nn.Module] = []
        in_dim = mlp_input_dim
        for out_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        self.user_bias = nn.Embedding(cardinalities["user_id"], 1, padding_idx=0) if self.use_user else None
        self.item_bias = nn.Embedding(cardinalities["item_id"], 1, padding_idx=0) if self.use_item else None
        self.output = nn.Linear(embedding_dim * int(self.use_gmf and architecture != "mf_residual") + hidden_dims[-1], 1)
        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))
        self.reset_parameters()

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
        nn.init.normal_(self.output.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _drop_ids(ids: torch.Tensor, p: float) -> torch.Tensor:
        if p <= 0.0:
            return ids
        mask = torch.rand(ids.shape, device=ids.device) < p
        return ids.masked_fill(mask, 0)

    def id_l2_penalties(self, batch: dict[str, torch.Tensor]):
        """Mean per-interaction squared norms of the original (pre-dropout) IDs.

        This is frequency-weighted regularization, not a global sum over the table.
        Unknown IDs use the zero padding row. Bias is penalized separately.
        """
        user = batch["user_id"].long()
        item = batch["item_id"].long()
        if self.independent_gmf:
            return ((self.user_gmf(user).square().sum(-1)+self.item_gmf(item).square().sum(-1)+self.user_mlp(user).square().sum(-1)+self.item_mlp(item).square().sum(-1)).mean(), (self.user_bias(user).square().sum(-1)+self.item_bias(item).square().sum(-1)).mean())
        embedding = self.global_mean.new_zeros(())
        bias = self.global_mean.new_zeros(())
        for module, ids in ((self.user_gmf,user),(self.item_gmf,item),(self.user_mlp,user),(self.item_mlp,item)):
            if module is not None:
                embedding = embedding + module(ids).square().sum(dim=-1).mean()
        for module, ids in ((self.user_bias,user),(self.item_bias,item)):
            if module is not None:
                bias = bias + module(ids).square().sum(dim=-1).mean()
        return embedding, bias

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        user = batch["user_id"].long()
        item = batch["item_id"].long()
        if self.training and self.id_dropout > 0:
            user = self._drop_ids(user, self.id_dropout)
            item = self._drop_ids(item, self.id_dropout)

        parts = []
        if self.use_user:
            parts.append(self.user_mlp(user))
        if self.use_item:
            parts.append(self.item_mlp(item))
        if self.use_side:
            parts.append(self.side_encoder(batch))
        mlp_output = self.mlp(torch.cat(parts, dim=-1))
        if self.independent_gmf:
            interaction = torch.cat([self.user_gmf(user)*self.item_gmf(item), mlp_output], dim=-1)
        elif self.architecture == "shared_neumf":
            interaction = torch.cat([parts[0]*parts[1], mlp_output], dim=-1)
        else:
            interaction = mlp_output
        residual = self.output(interaction).squeeze(-1)
        if self.architecture == "mf_residual":
            residual = residual + (parts[0]*parts[1]).sum(dim=-1)
        prediction = self.global_mean
        if self.use_user:
            prediction = prediction + self.user_bias(user).squeeze(-1)
        if self.use_item:
            prediction = prediction + self.item_bias(item).squeeze(-1)
        return self.transform_rating(prediction + residual)

    def transform_rating(self, raw_prediction: torch.Tensor) -> torch.Tensor:
        """Map raw scores to ratings, preserving the mean and local slope at initialization."""
        if self.output_mode == "linear":
            return raw_prediction
        p0 = ((self.global_mean - 1.0) / 4.0).clamp(1e-6, 1.0 - 1e-6)
        z0 = torch.logit(p0)
        scale = 4.0 * p0 * (1.0 - p0)
        return 1.0 + 4.0 * torch.sigmoid(z0 + (raw_prediction - self.global_mean) / scale)
