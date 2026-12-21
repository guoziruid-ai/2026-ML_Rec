import numpy as np
import pandas as pd
import pytest
import torch
from movie_ncf.data import FeatureProcessor, attach_metadata, make_dataset
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer


def sample():
    users=pd.DataFrame({'user_id':[1,2,3], 'gender':['M','M','F'], 'age_group':[18,18,25], 'occupation':[0,0,1]})
    items=pd.DataFrame({'item_id':[1,2,3,4], 'year':[1980,1981,2000,2010], 'genres':['A|B','B','A','A']})
    fit=attach_metadata(pd.DataFrame({'id':[1,2,3,4], 'user_id':[1,1,2,2], 'item_id':[1,2,1,3], 'day':[1,2,1,9], 'rating':[3,5,2,4]}),users,items)
    val=attach_metadata(pd.DataFrame({'id':[5,6], 'user_id':[1,3], 'item_id':[3,4], 'day':[17,17], 'rating':[5,1]}),users,items)
    return fit,val,users,items


@pytest.mark.parametrize('opts',[{'id_mode':'none'},{'id_mode':'user'},{'id_mode':'item'},{'side_mode':'none'},{'year_encoding':'none'},{'year_encoding':'onehot'},{'year_encoding':'decade'},{'year_encoding':'decade_embedding'},{'year_encoding':'year_decade'},{'history_mode':'counts'},{'history_mode':'stats'},{'history_mode':'genre'}])
def test_new_options(opts):
    fit,val,users,items=sample()
    proc=FeatureProcessor(opts).fit(fit,users,items)
    model=HybridNeuMF(proc.cardinalities, embedding_dim=4, preprocessing=opts)
    tr=Trainer(model,torch.device('cpu'),embedding_l2=.05)
    assert np.isfinite(tr.train_epoch(torch.utils.data.DataLoader(make_dataset(fit,proc,training=True),batch_size=2)))
    assert np.isfinite(tr.evaluate(torch.utils.data.DataLoader(make_dataset(val,proc),batch_size=2))[0])
    for k,v in proc.transform(val).items():
        np.testing.assert_array_equal(v,FeatureProcessor.from_dict(proc.to_dict()).transform(val)[k])
    if opts.get('id_mode') in ('none','user','item'):
        model.eval(); batch=next(iter(torch.utils.data.DataLoader(make_dataset(val,proc),batch_size=2))); pred=model(batch)
        for key,mode in [('user_id','item'),('item_id','user')]:
            if opts['id_mode'] in ('none',mode):
                changed=dict(batch); changed[key]=torch.zeros_like(batch[key]); torch.testing.assert_close(model(changed),pred)
    if opts.get('side_mode')=='none':
        assert model.side_encoder is None


@pytest.mark.parametrize('mode',['counts','stats','genre'])
def test_no_own_target(mode):
    fit,val,users,items=sample(); opts={'history_mode':mode}
    proc=FeatureProcessor(opts).fit(fit,users,items)
    a=proc.transform(fit,training=True)['history'][0]
    altered=fit.copy(); altered.loc[0,'rating']=1
    p2=FeatureProcessor(opts).fit(altered,users,items)
    np.testing.assert_allclose(a,p2.transform(altered,training=True)['history'][0],atol=1e-7)
    # Validation labels are irrelevant, including when absent entirely.
    b=proc.transform(val)['history']; np.testing.assert_array_equal(b,proc.transform(val.drop(columns='rating'))['history'])
    assert np.isfinite(b).all()
    assert b[1,0]==0 # unseen user
    assert b[1,1 if mode=='counts' else 3]==0 # unseen item
