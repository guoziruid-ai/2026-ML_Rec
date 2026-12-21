from __future__ import annotations

import torch
import torch.nn as nn


class SideFeatureEncoder(nn.Module):
    def __init__(self, cardinalities: dict[str, int], genre_dim: int = 16, day_dim: int = 8):
        super().__init__()
        self.gender = nn.Embedding(cardinalities["gender"], 2, padding_idx=0)
        self.age_group = nn.Embedding(cardinalities["age_group"], 4, padding_idx=0)
        self.occupation = nn.Embedding(cardinalities["occupation"], 8, padding_idx=0)
        self.year = nn.Embedding(cardinalities["year"], 8, padding_idx=0)
        self.genres = nn.Linear(cardinalities["genres"], genre_dim, bias=False)
        self.day = nn.Sequential(nn.Linear(1, day_dim), nn.ReLU())
        self.output_dim = 2 + 4 + 8 + 8 + genre_dim + day_dim

    def forward(self, batch):
        return torch.cat(
            [
                self.gender(batch["gender"].long()),
                self.age_group(batch["age_group"].long()),
                self.occupation(batch["occupation"].long()),
                self.year(batch["year"].long()),
                self.genres(batch["genres"].float()),
                self.day(batch["day"].float()),
            ],
            dim=-1,
        )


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
    ):
        super().__init__()
        self.id_dropout = float(id_dropout)
        self.side_encoder = SideFeatureEncoder(cardinalities)

        # GMF embeddings
        self.user_gmf = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0)
        self.item_gmf = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0)

        # Independent embeddings for the MLP branch
        self.user_mlp = nn.Embedding(cardinalities["user_id"], embedding_dim, padding_idx=0)
        self.item_mlp = nn.Embedding(cardinalities["item_id"], embedding_dim, padding_idx=0)

        mlp_input_dim = 2 * embedding_dim + self.side_encoder.output_dim
        layers: list[nn.Module] = []
        in_dim = mlp_input_dim
        for out_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        self.user_bias = nn.Embedding(cardinalities["user_id"], 1, padding_idx=0)
        self.item_bias = nn.Embedding(cardinalities["item_id"], 1, padding_idx=0)
        self.output = nn.Linear(embedding_dim + hidden_dims[-1], 1)
        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        nn.init.zeros_(self.user_bias.weight)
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
        embedding = (
            self.user_gmf(user).square().sum(dim=-1)
            + self.item_gmf(item).square().sum(dim=-1)
            + self.user_mlp(user).square().sum(dim=-1)
            + self.item_mlp(item).square().sum(dim=-1)
        ).mean()
        bias = (
            self.user_bias(user).square().sum(dim=-1)
            + self.item_bias(item).square().sum(dim=-1)
        ).mean()
        return embedding, bias

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        user = batch["user_id"].long()
        item = batch["item_id"].long()
        if self.training and self.id_dropout > 0:
            user = self._drop_ids(user, self.id_dropout)
            item = self._drop_ids(item, self.id_dropout)

        # Generalized Matrix Factorization branch
        gmf = self.user_gmf(user) * self.item_gmf(item)

        # Side information + ID embeddings through MLP
        side = self.side_encoder(batch)
        mlp_input = torch.cat([self.user_mlp(user), self.item_mlp(item), side], dim=-1)
        mlp_output = self.mlp(mlp_input)

        interaction = torch.cat([gmf, mlp_output], dim=-1)
        residual = self.output(interaction).squeeze(-1)
        prediction = (
            self.global_mean
            + self.user_bias(user).squeeze(-1)
            + self.item_bias(item).squeeze(-1)
            + residual
        )
        return prediction
