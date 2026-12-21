"""Offline historical features: LOO for fitting rows, frozen fit for queries.
Not a strict online/time-prefix feature store. No validation/test ratings used.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class HistoryFeatures:
    def __init__(self, mode: str, alpha: float = 20.0):
        if mode not in ('counts', 'stats', 'genre'):
            raise ValueError(mode)
        self.mode = mode
        self.alpha = alpha

    def fit(self, frame, genres):
        if len(frame) < 2 or not frame.id.is_unique:
            raise ValueError('History needs >=2 unique fit rows')
        y = frame.rating.to_numpy(dtype=np.float64)
        if not np.isfinite(y).all() or not ((y >= 1) & (y <= 5)).all():
            raise ValueError('Invalid ratings')
        self.total = [len(y), float(y.sum()), float(y @ y)]
        self.tables = {}
        for key in ('user_id', 'item_id'):
            tmp = pd.DataFrame({'key': frame[key].astype(str), 'y': y, 'y2': y*y})
            a = tmp.groupby('key').agg(n=('y','size'), s=('y','sum'), q=('y2','sum'))
            self.tables[key] = {str(k): list(map(float, v)) for k,v in zip(a.index, a.to_numpy())}
        self.genre_tables = {}
        if self.mode == 'genre':
            users = frame.user_id.astype(str).to_numpy()
            keys, idx = np.unique(users, return_inverse=True)
            c = np.zeros((len(keys), genres.shape[1]), dtype=np.float64)
            s = np.zeros_like(c)
            np.add.at(c, idx, genres)
            np.add.at(s, idx, genres*y[:,None])
            self.genre_tables = {str(k): [a.tolist(), b.tolist()] for k,a,b in zip(keys,c,s)}
        return self

    def transform(self, frame, genres, training=False):
        n = len(frame)
        y = frame.rating.to_numpy(dtype=np.float64) if training else np.zeros(n)
        d = int(training)
        total_n, total_s, total_q = self.total
        prior = (total_s-y)/(total_n-d)
        prior2 = (total_q-y*y)/(total_n-d)
        parts = []
        for key in ('user_id', 'item_id'):
            arr = np.asarray([self.tables[key].get(k,[0.,0.,0.]) for k in frame[key].astype(str)],dtype=np.float64).reshape(n,3)
            count, s, q = arr.T
            count = count-d
            s = s-y
            q = q-y*y
            if np.any(count < 0):
                raise ValueError('Training transform requires fitted interactions')
            # Fixed scale, independent of labels; no per-row scaling leakage.
            parts.append(np.log1p(count)/np.log(101.0))
            mean = (s+self.alpha*prior)/(count+self.alpha)
            if self.mode != 'counts':
                second = (q+self.alpha*prior2)/(count+self.alpha)
                std = np.sqrt(np.maximum(second-mean*mean,0))
                parts.extend([(mean-3)/2, std/2])
            if key == 'user_id':
                user_mean = mean
        if self.mode == 'genre':
            k = genres.shape[1]
            arr = np.asarray([self.genre_tables.get(u, [[0.]*k,[0.]*k]) for u in frame.user_id.astype(str)],dtype=np.float64).reshape(n,2,k)
            c = arr[:,0,:]-d*genres
            s = arr[:,1,:]-y[:,None]*genres
            if np.any(c < 0):
                raise ValueError('Invalid LOO genre counts')
            mean = (s+self.alpha*user_mean[:,None])/(c+self.alpha)
            parts.extend(((mean-user_mean[:,None])/2).T)
        out = np.column_stack(parts).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite historical features')
        return out

    def to_dict(self):
        return {'mode':self.mode,'alpha':self.alpha,'total':self.total,'tables':self.tables,'genre_tables':self.genre_tables}

    @classmethod
    def from_dict(cls, state):
        obj = cls(state['mode'], state['alpha'])
        obj.total, obj.tables, obj.genre_tables = state['total'], state['tables'], state['genre_tables']
        return obj
