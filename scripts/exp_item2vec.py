import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from themusic.collect import history_sequences, read_playlists
from themusic.evaluate import *
from themusic.history import TasteProfile
from themusic.item2vec import Item2VecConfig, train_item2vec

pls=read_playlists(Path('~/.themusic/data/playlists.jsonl').expanduser())
taste=TasteProfile.load(Path('~/.themusic/history.json').expanduser())
train,test=split(pls,0.1); test=test[:600]
ut,held=user_holdout(taste,50)
corpus=train+history_sequences(ut)
def knn_scores(V, idx, w, p=2.0, topn=None):
    S=V@V[list(idx)].T  # n x h
    S=np.maximum(S,0)**p
    return S@np.asarray(w)/np.sum(w)
def run(cfg, center=True):
    m=train_item2vec(corpus,cfg)
    if not center:
        pass
    V=m.vectors; idx_of=m.index
    rng=random.Random(7); res=defaultdict(list)
    for pl in test:
        items=list(dict.fromkeys(idx_of[k] for k in pl.keys if k in idx_of))
        if len(items)<10: continue
        rng.shuffle(items); cut=len(items)//2; seen,hid=items[:cut],set(items[cut:])
        q=V[seen].mean(0); q/=np.linalg.norm(q)
        res['centroid'].append(metrics(V@q,hid,seen,(10,50)))
        for p in (1,3):
            res[f'knn p{p}'].append(metrics(knn_scores(V,seen,[1]*len(seen),p),hid,seen,(10,50)))
    known=[(idx_of[k],w) for k,w in ut.track_weights.items() if k in idx_of and w>0]
    i,w=zip(*known); hid={idx_of[k] for k in held if k in idx_of}
    u={}
    u['centroid']=metrics(V@m.taste_vector(ut),hid,i,(10,50))
    for p in (1,3): u[f'knn p{p}']=metrics(knn_scores(V,i,w,p),hid,i,(10,50))
    for k,v in res.items():
        mm={a:np.mean([r[a] for r in v]) for a in v[0]}
        print(f"  {k:10s} cont ndcg10={mm['ndcg@10']:.3f} r50={mm['recall@50']:.3f} | user ndcg10={u[k]['ndcg@10']:.3f} r50={u[k]['recall@50']:.3f}")
for name,cfg in [
  ('default',Item2VecConfig()),
  ('numpy',Item2VecConfig(backend='numpy',epochs=5)),
  ('win50 ep30',Item2VecConfig(window=50,epochs=30)),
  ('win50 ep30 neg15 samp1e-4',Item2VecConfig(window=50,epochs=30,negative=15,sample=1e-4)),
  ('dim128 win50 ep30',Item2VecConfig(dim=128,window=50,epochs=30)),
]:
    print(name); sys.stdout.flush(); run(cfg)
