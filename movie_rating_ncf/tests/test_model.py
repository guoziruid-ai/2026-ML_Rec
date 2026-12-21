import torch

from movie_ncf.model import HybridNeuMF


def test_forward_shape_and_range_of_shapes():
    cardinalities = {
        "user_id": 11,
        "item_id": 9,
        "gender": 3,
        "age_group": 8,
        "occupation": 22,
        "year": 82,
        "genres": 18,
    }
    model = HybridNeuMF(cardinalities, embedding_dim=16)
    batch_size = 7
    batch = {
        "user_id": torch.randint(1, 11, (batch_size,)),
        "item_id": torch.randint(1, 9, (batch_size,)),
        "gender": torch.randint(1, 3, (batch_size,)),
        "age_group": torch.randint(1, 8, (batch_size,)),
        "occupation": torch.randint(1, 22, (batch_size,)),
        "year": torch.randint(1, 82, (batch_size,)),
        "genres": torch.randint(0, 2, (batch_size, 18)).float(),
        "day": torch.randn(batch_size, 1),
    }
    output = model(batch)
    assert output.shape == (batch_size,)
    output.mean().backward()
