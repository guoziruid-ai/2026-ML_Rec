import math
import pytest
import torch
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer

C = dict(user_id=6041, item_id=3628, gender=3, age_group=8,
         occupation=22, year=82, genres=18, history=24)


def make_batch(n=3):
    ids = torch.arange(n) % 3
    return dict(user_id=ids, item_id=ids, gender=ids % 3,
                age_group=ids, occupation=ids, year=ids,
                genres=torch.zeros(n, 18), day=torch.zeros(n, 1),
                history=torch.zeros(n, 24))


@pytest.mark.parametrize('arch,params', [('neumf',657340), ('shared_neumf',347932), ('mf_residual',347900)])
@pytest.mark.parametrize('mode', ['linear','sigmoid'])
def test_architectures(arch, params, mode):
    model = HybridNeuMF(C, architecture=arch, output_mode=mode, preprocessing={'history_mode':'genre'})
    assert sum(p.numel() for p in model.parameters()) == params
    batch = make_batch()
    pred = model(batch)
    assert pred.shape == (3,) and torch.isfinite(pred).all()
    if mode == 'sigmoid':
        assert ((pred >= 1) & (pred <= 5)).all()
    trainer = Trainer(model, torch.device('cpu'), embedding_l2=.05)
    assert math.isfinite(trainer.train_epoch([{**batch, 'rating':torch.tensor([1.,3.,5.])}]))
    model.eval()
    with torch.no_grad():
        a = model(batch)
        for j in range(3):
            single = model({k:v[j:j+1] for k,v in batch.items()})
            torch.testing.assert_close(single, a[j:j+1])
    for table in (model.user_gmf,model.item_gmf,model.user_mlp,model.item_mlp,model.user_bias,model.item_bias):
        if table is not None:
            assert torch.count_nonzero(table.weight[0]) == 0
    clone = HybridNeuMF(C, architecture=arch, output_mode=mode, preprocessing={'history_mode':'genre'})
    clone.load_state_dict(model.state_dict()); clone.eval()
    torch.testing.assert_close(clone(batch),model(batch))


def test_sigmoid_calibration():
    model = HybridNeuMF(C, output_mode='sigmoid', global_mean=3.625323744)
    raw = model.global_mean.clone().requires_grad_()
    out = model.transform_rating(raw)
    torch.testing.assert_close(out, model.global_mean)
    out.backward()
    torch.testing.assert_close(raw.grad,torch.ones_like(raw))
    scores = torch.linspace(-100,100,1001)
    y = model.transform_rating(scores)
    assert ((y>=1)&(y<=5)).all()
    assert (y.diff()>=0).all()


@pytest.mark.parametrize('arch', ['shared_neumf','mf_residual'])
def test_shared_l2_once(arch):
    model = HybridNeuMF(C, architecture=arch, embedding_dim=4)
    assert model.user_gmf is None and model.item_gmf is None
    with torch.no_grad():
        model.user_mlp.weight[1:].fill_(1)
        model.item_mlp.weight[1:].fill_(1)
        model.user_bias.weight[1:].fill_(2)
        model.item_bias.weight[1:].fill_(2)
    batch = {'user_id':torch.tensor([1,1,0]), 'item_id':torch.tensor([2,3,0])}
    e,b=model.id_l2_penalties(batch)
    torch.testing.assert_close(e, torch.tensor(16/3))
    torch.testing.assert_close(b, torch.tensor(16/3))
    (e+b).backward()
    assert model.user_mlp.weight.grad[0].abs().sum() == 0
    assert model.user_mlp.weight.grad[4].abs().sum() == 0
    assert model.user_mlp.weight.grad[1].abs().sum() > 0


def test_direct_dot_product():
    model=HybridNeuMF(C, architecture='mf_residual', embedding_dim=4)
    with torch.no_grad():
        model.output.weight.zero_(); model.output.bias.zero_()
        model.user_mlp.weight[1].fill_(.2); model.item_mlp.weight[1].fill_(.5)
    model.eval(); batch=make_batch()
    expected=model.global_mean+(model.user_mlp(batch['user_id'])*model.item_mlp(batch['item_id'])).sum(-1)
    torch.testing.assert_close(model(batch),expected)


@pytest.mark.parametrize('std', [.02,.05,.1])
def test_embedding_initialization(std):
    torch.manual_seed(42)
    base=HybridNeuMF(C)
    torch.manual_seed(42)
    model=HybridNeuMF(C, embedding_init_std=std)
    for name in ('user_gmf','item_gmf','user_mlp','item_mlp'):
        table=getattr(model,name)
        assert abs(table.weight[1:].std().item()-std)<std*.02
        assert not torch.count_nonzero(table.weight[0])
    for name,v in base.state_dict().items():
        if not name.startswith(('user_gmf.','item_gmf.','user_mlp.','item_mlp.')):
            torch.testing.assert_close(v,model.state_dict()[name],rtol=0,atol=0)


@pytest.mark.parametrize('kwargs',[{'architecture':'bad'},{'output_mode':'bad'}, {'embedding_init_std':0}, {'embedding_init_std':float('nan')}, {'architecture':'mf_residual','preprocessing':{'id_mode':'none'}}, {'output_mode':'sigmoid','global_mean':5.}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        HybridNeuMF(C,**kwargs)
