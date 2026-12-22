"""Expérience secondaire appariée sur tenseurs de test. Ne pas agréger au test terrain."""
import numpy as np
import torch, json
from pathlib import Path
from modele import Detecteur,backbone,features,scores,gradcam,indices,DEVICE,HIST,REF
from experience import persistance
import pandas as pd
from donnees import reconstruire
import matplotlib.pyplot as plt

def perturber(frames,kind,i):
    # Hypothèses visuelles simplifiées, sans prétention de simulation physique.
    n,h,w,_=frames.shape
    y,x=np.mgrid[:h,:w]/np.array([h,w])[:,None,None]
    t=np.clip((np.arange(n)[:,None,None]-4)/12,0,1)
    centre=.28+.12*i
    blanc=np.array([222,227,233])
    if kind=='voile diffus':
        alpha=t*.62*np.exp(-((y-.53)/.32)**2)
    if kind=='nuage mobile':
        alpha=t*.65*np.exp(-((x-.18-.57*t)/.20)**2-((y-.27)/.07)**2)
    if kind=='jet de vapeur':
        alpha=t*.85*np.exp(-((x-centre-.05*np.sin(17*y+8*t))/.045)**2-((y-.46)/.14)**2)
    if kind=='halo lumineux':
        blanc=np.array([255,205,101])
        alpha=(t>.25)*(.72+.15*np.sin(22*t))*np.exp(-((x-centre)/.09)**2-((y-.59)/.13)**2)
    return np.clip(frames*(1-alpha[...,None])+blanc*alpha[...,None],0,255).astype(np.uint8)

def analyser(loader,root='resultats'):
    d=Path(root)
    raw=json.loads(Path('sources.json').read_text(encoding='utf8'))
    items={m['id']:m for m in raw if m['split']=='test'}
    traces=json.loads((d/'traces.json').read_text(encoding='utf8'))
    seuil=json.loads((d/'bilan.json').read_text())['equilibre']['seuil']
    net=backbone()
    model=Detecteur().to(DEVICE)
    model.load_state_dict(torch.load(d/'detecteur.pt',map_location=DEVICE,weights_only=True))
    model.eval()
    rows=[]
    for i,k in enumerate(list(items)[:4]):
        frames=loader(items[k])[0]
        ref=next(r for r in traces if r['id']==k and r['classe']==0)
        for kind in ['voile diffus','nuage mobile','jet de vapeur','halo lumineux']:
            x=perturber(frames,kind,i)
            z=torch.tensor(features(net,x),device=DEVICE,dtype=torch.float32)
            with torch.no_grad():p=scores(model,z[None]).sigmoid().cpu().numpy()
            score=float(persistance(p).max())
            rows.append(dict(id=k,simulation=kind,score_origine=ref['score'],score=score,
                       alerte=int(score>=seuil),nouvelle=int(score>=seuil and not ref['alerte'])))
        print('Perturbations',k,flush=True)
    pd.DataFrame(rows).to_csv(d/'simulations.csv',index=False)
    for issue in ['FP','FN','VP','VN']:
        cases=[r for r in traces if r['issue']==issue]
        if not cases: continue
        r=max(cases,key=lambda r:r['score'])
        frames=loader(items[r['id']])[r['classe']]
        t=r['indice']
        cam=gradcam(net,model,frames,t)
        fig,axs=plt.subplots(1,3,figsize=(10.8,2.45),layout='constrained')
        for ax,frame,title in zip(axs,[frames[0],frames[t],frames[t]],['Référence initiale',f'Image {t+1} sur 20','Contribution positive']):
            ax.imshow(frame);ax.axis('off');ax.set_title(title,fontsize=10)
        axs[-1].imshow(cam,cmap='inferno',alpha=.53,extent=(-.5,383.5,215.5,-.5),interpolation='bilinear',vmin=0,vmax=1)
        fig.savefig(d/(issue+'.jpg'),dpi=140);plt.close(fig)
        (d/(issue+'.json')).write_text(json.dumps(r))
        np.save(d/(issue+'.npy'),frames)
        print(issue,r['id'],flush=True)

if __name__=='__main__':
    cache=Path('cache');cache.mkdir(exist_ok=True)
    analyser(lambda item:reconstruire(item,cache))
