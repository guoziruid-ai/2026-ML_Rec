import numpy as np
import pandas as pd
import pytest
import torch
from movie_ncf.data import FeatureProcessor, attach_metadata, make_dataset
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer

@pytest.mark.parametrize('opts', [{}, {'categorical_encoding':'onehot'}, {'year_encoding':'numeric'}, {'year_encoding':'both'}, {'day_transform':'zscore'}, {'day_transform':'minmax'}, {'genre_encoding':'direct'}, {'categorical_encoding':'onehot','year_encoding':'both','day_transform':'minmax','genre_encoding':'direct'}])
def test_preprocessing(opts):
    users = pd.DataFrame({'user_id':[1,2], 'gender':['M','F'], 'age_group':[18,25], 'occupation':[0,1]})
    items = pd.DataFrame({'item_id':[1,2,3], 'year':[1980,2000,2010], 'genres':['A|B','B','A']})
    fit = attach_metadata(pd.DataFrame({'id':[1,2], 'user_id':[1,2], 'item_id':[1,2], 'day':[1,9], 'rating':[3,4]}),users,items)
    val = attach_metadata(pd.DataFrame({'id':[3], 'user_id':[1], 'item_id':[3], 'day':[17], 'rating':[5]}),users,items)
    proc = FeatureProcessor(opts).fit(fit,users,items)
    f = proc.transform(fit); v = proc.transform(val)
    assert v['item_id'][0] == 0
    assert np.isfinite(v['day']).all()
    if opts.get('day_transform') == 'minmax':
        np.testing.assert_allclose(f['day'].ravel(),[0,1]); assert v['day'][0,0] == 2
    if opts.get('year_encoding') in ('numeric','both'):
        np.testing.assert_allclose(f['year_numeric'].ravel(),[-1,1]); assert v['year_numeric'][0,0] == 2
    loaded = FeatureProcessor.from_dict(proc.to_dict())
    for key,value in v.items(): np.testing.assert_array_equal(value,loaded.transform(val)[key])
    model = HybridNeuMF(proc.cardinalities, embedding_dim=4, preprocessing=opts)
    ds = make_dataset(fit,proc)
    loader = torch.utils.data.DataLoader(ds,batch_size=2)
    trainer = Trainer(model,torch.device('cpu'),embedding_l2=.05)
    assert np.isfinite(trainer.train_epoch(loader))
    score, pred, _ = trainer.evaluate(torch.utils.data.DataLoader(make_dataset(val,proc),batch_size=1))
    assert np.isfinite(score) and pred.shape == (1,)
