import torch
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer


def test_id_penalty_values_and_gradients():
    c = dict(user_id=5, item_id=6, gender=3, age_group=8, occupation=22, year=82, genres=18)
    model = HybridNeuMF(c, embedding_dim=4)
    batch = {"user_id": torch.tensor([1,1,0]), "item_id": torch.tensor([2,3,0])}
    with torch.no_grad():
        for table in [model.user_gmf, model.item_gmf, model.user_mlp, model.item_mlp]:
            table.weight[1:].fill_(1.)
        model.user_bias.weight[1:].fill_(2.)
        model.item_bias.weight[1:].fill_(2.)
    e, b = model.id_l2_penalties(batch)
    torch.testing.assert_close(e, torch.tensor(32/3))
    torch.testing.assert_close(b, torch.tensor(16/3))
    (e+b).backward()
    assert model.user_gmf.weight.grad[0].abs().sum() == 0
    assert model.user_gmf.weight.grad[4].abs().sum() == 0
    assert model.user_gmf.weight.grad[1].abs().sum() > 0


def test_regularized_trainer_epoch():
    c = dict(user_id=5, item_id=6, gender=3, age_group=8, occupation=22, year=82, genres=18)
    model = HybridNeuMF(c, embedding_dim=4)
    batch = dict(user_id=torch.tensor([1,2]), item_id=torch.tensor([2,3]), gender=torch.tensor([1,2]), age_group=torch.tensor([1,2]), occupation=torch.tensor([1,2]), year=torch.tensor([1,2]), genres=torch.zeros(2,18), day=torch.zeros(2,1), rating=torch.tensor([3.,4.]))
    trainer = Trainer(model, torch.device("cpu"), embedding_l2=.05, bias_l2=.01)
    assert 0 <= trainer.train_epoch([batch]) < 10
