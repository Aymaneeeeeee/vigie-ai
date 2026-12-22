"""Deuxième expérience exploratoire. Statistiques de changements locaux, caméra fixe."""
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
from pathlib import Path
import json,pandas as pd

def descripteurs(rgb):
    # Supprimer l'horodatage, les coins et le bas de la vue.
    a=rgb[:,16:176,12:372].astype(np.float32)/255
    g=a[...,0]*.3+a[...,1]*.59+a[...,2]*.11
    ref=g[:3].mean(0)
    delta=g-ref
    # Cellules de 4 x 4. Mesure de la variation de luminosité et de texture.
    def grid(z):
        return z.reshape(len(z),40,4,90,4).mean(axis=(2,4))
    l=grid(g)
    diff=grid(delta)
    contrast=np.sqrt(np.maximum(grid(g*g)-l*l,0))
    lost=contrast[:3].mean(0)-contrast
    sat=grid(a.max(-1)-a.min(-1))
    desat=sat[:3].mean(0)-sat
    res=[]
    for side in [2,5]:
        def filt(z):return uniform_filter(z,(1,side,side),mode='reflect')
        d=filt(diff)
        centre=d-np.median(d,axis=(1,2),keepdims=True)
        local=d-uniform_filter(d,(1,11,11),mode='reflect')
        for z in [centre,-centre,abs(centre),abs(local),filt(lost),filt(desat)]:
            # Un changement isolé est comparé à la dispersion dans le reste de la scène.
            z=z[:,6:38,1:-1].reshape(len(z),-1)
            top=np.partition(z,[-40,-8,-3],axis=1)
            high=top[:,-3:].mean(1)
            mid=top[:,-40:-8].mean(1)
            res.extend([high,mid,np.log((np.maximum(high,0)+.01)/(np.maximum(mid,0)+.01))])
    return np.stack(res,axis=1)

def vecteurs(x):
    w=np.lib.stride_tricks.sliding_window_view(x[:,3:],4,axis=1)
    return np.concatenate([w.mean(-1),w[:,:,:,-1]-w[:,:,:,0]],axis=-1)

def fit(x,y):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000))
    z=vecteurs(x)
    m.fit(z.reshape(-1,z.shape[-1]),np.repeat(y,z.shape[1]))
    return m

def predict(m,x):
    z=vecteurs(x)
    return m.predict_proba(z.reshape(-1,z.shape[-1]))[:,1].reshape(len(x),-1)

def run(destination="resultats",recalculer=False):
    from experience import bilan,choisir,persistance
    raw=np.load('donnees.npz')
    y,t,s=raw['y'],raw['times'],raw['split']
    if recalculer or not Path("changements.npy").exists():
        ds=json.loads(Path('sources.json').read_text(encoding='utf8'))
        x=np.stack([descripteurs(a) for i in ds for a in np.load(Path('cache')/(i['id']+'.npy'))])
        np.save('changements.npy',x)
    x=np.load('changements.npy')
    tr=s=='train';val=s=='val';test=s=='test'
    model=fit(x[tr],y[tr])
    p=predict(model,x[val])
    seuils=choisir([bilan(y[val],p,t[val],k/100) for k in range(1,100)])
    p=predict(model,x[test]); v=persistance(p).max(1)
    stats={k:bilan(y[test],p,t[test],th) for k,th in seuils.items()}
    stats.update(auc=float(roc_auc_score(y[test],v)),ap=float(average_precision_score(y[test],v)))
    d=Path(destination); d.mkdir(exist_ok=True)
    (d/'comparaison.json').write_text(json.dumps(stats,indent=2))
    pd.DataFrame(dict(id=raw['group'][test],classe=y[test],type=raw['type'][test],score=v,
                   alerte=v>=seuils['equilibre'],scores=p.tolist())).to_csv(d/'comparaison.csv',index=False)
    print(stats)
if __name__=="__main__":
    import sys
    run(recalculer="--recalculer" in sys.argv)
