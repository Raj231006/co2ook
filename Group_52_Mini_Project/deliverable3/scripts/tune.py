import sys, itertools; sys.path.insert(0,'.'); sys.path.insert(0,'./scripts')
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import svds
import core
from gold_swaps import GOLD
D="../deliverable1/data/clean/"
r=pd.read_csv(D+"recipes_clean.csv",usecols=["ingredients"])
recs=[sorted(set(str(x).split(";"))) for x in r.ingredients]
cnt={}
for rc in recs:
    for i in rc: cnt[i]=cnt.get(i,0)+1
store=core.Store()
def embed(minr,dim,p,drop,smooth,posonly=True,shift=0.0):
    vocab=sorted(i for i,c in cnt.items() if c>=minr); ix={v:k for k,v in enumerate(vocab)}; n=len(vocab)
    rows=[];cols=[]
    for rc in recs:
        ids=[ix[i] for i in rc if i in ix]
        for a in ids:
            for b in ids:
                if a!=b: rows.append(a);cols.append(b)
    C=sp.coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(n,n)).tocsr().tocoo()
    tot=C.data.sum(); rp=np.asarray(sp.csr_matrix(C).sum(1)).ravel()/tot
    cx=np.asarray(sp.csr_matrix(C).sum(1)).ravel()**smooth; cx/=cx.sum()
    pmi=np.log((C.data/tot)/(rp[C.row]*cx[C.col]))-shift
    k=pmi>0
    P=sp.coo_matrix((pmi[k],(C.row[k],C.col[k])),shape=(n,n)).tocsr()
    U,S,_=svds(P,k=dim,v0=np.random.default_rng(0).standard_normal(n)); o=np.argsort(-S); U=U[:,o]; S=S[o]
    E=(U*S**p)[:,drop:]; E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
    return vocab,E
def score(vocab,E,minsim):
    store.vocab=vocab; store.emb=E.astype(np.float32); store.vidx={v:i for i,v in enumerate(vocab)}
    c=store.ing[store.ing.candidate_ok]; c=c[c.index.isin(store.vidx)]
    store.cand=c; store.cand_idx=np.array([store.vidx[i] for i in c.index]); store.cand_sub_class=c.sub_class.values
    store.cand_factor=c.factor.values; store.cand_category=c.category.values
    h5=h10=0;n=0;prec=[]
    for o,acc in GOLD.items():
        if o not in store.vidx or o not in store.ing.index: continue
        n+=1; d=core.suggest(store,o,top=10,min_sim=minsim)
        names=list(d.substitute)
        h5+= any(a in names[:5] for a in acc); h10+= any(a in names for a in acc)
        prec.append(np.mean([a in acc for a in names[:5]]) if names[:5] else 0)
    return n,h5/n,h10/n,np.mean(prec)
if __name__=="__main__":
    res=[]
    for minr,dim,p,drop,smooth in itertools.product([10,5],[64,100,200],[0.0,0.5],[0,2],[0.75,1.0]):
        v,E=embed(minr,dim,p,drop,smooth)
        n,h5,h10,pr=score(v,E,0.0)
        res.append((minr,dim,p,drop,smooth,n,round(h5,3),round(h10,3),round(pr,3)))
        print(res[-1],flush=True)
