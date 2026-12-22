"""Entraînement, sélection sur validation, puis évaluation par extrait."""
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from modele import Detecteur, scores, HIST, REF, N, DEVICE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def fit(x,y):
    torch.manual_seed(15)
    model=Detecteur().to(DEVICE)
    train=x[:,REF:].flatten(0,1)
    model.center.copy_(train.mean(0))
    model.scale.copy_(train.std(0).clamp_min(.001))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    trace=[]
    for epoch in range(24):
        losses=[]
        for batch in torch.randperm(len(x),device=DEVICE).split(16):
            opt.zero_grad()
            pred=scores(model,x[batch])
            loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,y[batch,None].expand_as(pred))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.item()*len(batch))
        trace.append(dict(epoch=epoch+1,loss=sum(losses)/len(x)))
    return model.eval(),trace

def persistance(p):
    # Une alerte au second de deux scores successifs au-dessus du seuil.
    return np.minimum(p[:,1:],p[:,:-1])

def bilan(y,p,t,threshold):
    h=persistance(p)>=threshold
    a=h.any(1)
    pos=y==1
    tp=int((a&pos).sum()); fp=int((a&~pos).sum())
    fn=int((~a&pos).sum()); tn=int((~a&~pos).sum())
    dt=t[np.arange(len(y)),h.argmax(1)+REF+HIST][pos&a]
    return dict(seuil=round(float(threshold),4),VP=tp,FP=fp,FN=fn,VN=tn,
        rappel=tp/(tp+fn),precision=tp/max(1,tp+fp),f1=2*tp/max(1,2*tp+fp+fn),
        taux_FP=fp/(fp+tn),taux_FN=fn/(tp+fn),exactitude=(tp+tn)/len(y),
        mediane_s=float(np.median(dt)) if len(dt) else None,
        rappel_5min=float((dt<=300).sum()/(tp+fn)))

def choisir(val):
    return {nom:min(val,key=lambda d:(d['FP']+c*d['FN'],-d['f1'],abs(d['seuil']-.5)))['seuil']
            for nom,c in [('prudent',.5),('equilibre',1),('sensible',2)]}

def graphiques(y,p,tab,ref,d):
    v=persistance(p).max(1)
    f,r,_=roc_curve(y,v); pr,rc,_=precision_recall_curve(y,v)
    fig,ax=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
    teal,red='#007970','#c34826'
    ax[0].step(f,r,where='post',color=teal); ax[0].plot([0,1],[0,1],'--',c='#a8adb2')
    ax[0].set(title=f'ROC   ·   AUC {roc_auc_score(y,v):.3f}',xlabel='Taux de faux positifs',ylabel='Rappel')
    ax[1].step(rc,pr,where='post',color=teal)
    ax[1].set(title=f'Précision–rappel   ·   AP {average_precision_score(y,v):.3f}',xlabel='Rappel',ylabel='Précision')
    for k,l,c in [('taux_FP','Fausses alarmes',red),('taux_FN','Incendies manqués',teal)]:
        ax[2].plot(tab.seuil,tab[k],label=l,color=c)
    ax[2].axvline(ref,color='#1e3542',linestyle='--'); ax[2].legend(fontsize=8)
    ax[2].set(title='Compromis sur le test',xlabel='Seuil',ylabel='Taux')
    for a in ax:
        a.set(xlim=(-.02,1.02),ylim=(-.03,1.05));a.spines[['top','right']].set_visible(False);a.grid(alpha=.15)
    fig.savefig(d/'courbes.png',dpi=160); plt.close(fig)

def run(source='donnees.npz',destination='resultats'):
    d=Path(destination);d.mkdir(parents=True,exist_ok=True)
    raw=np.load(source,allow_pickle=False)
    x=torch.tensor(raw['x'],dtype=torch.float32,device=DEVICE)
    y=raw['y']; times=raw['times']; group=raw['group']; split=raw['split']
    assert all(len(set(split[group==g]))==1 for g in set(group))
    assert np.all(times[y==1,REF+HIST-1]==0) and np.all(times[y==0]<0)
    a,b,c=[np.flatnonzero(split==s) for s in ['train','val','test']]
    model,trace=fit(x[a],torch.tensor(y[a],dtype=torch.float32,device=DEVICE))
    pd.DataFrame(trace).to_csv(d/'apprentissage.csv',index=False)
    torch.save(model.state_dict(),d/'detecteur.pt')
    grid=np.arange(1,100)/100
    with torch.no_grad():
        pv=scores(model,x[b]).sigmoid().cpu().numpy().astype(float)
    val=[bilan(y[b],pv,times[b],t) for t in grid]
    thresholds=choisir(val)
    pd.DataFrame(val).to_csv(d/'validation.csv',index=False)
    th=thresholds['equilibre']
    with torch.no_grad():
        p=scores(model,x[c]).sigmoid().cpu().numpy().astype(float)
    test=[bilan(y[c],p,times[c],t) for t in grid]
    tab=pd.DataFrame(test);tab.to_csv(d/'seuils_test.csv',index=False)
    summary={k:bilan(y[c],p,times[c],t) for k,t in thresholds.items()}
    v=persistance(p).max(1)
    summary.update(auc=float(roc_auc_score(y[c],v)),ap=float(average_precision_score(y[c],v)),
                   n_dates={s:len(set(group[split==s])) for s in set(split)})
    (d/'bilan.json').write_text(json.dumps(summary,indent=2))
    rows=[]
    for i,j in enumerate(c):
        z=persistance(p[i:i+1])[0]; alarm=np.where(z>=th)[0]
        t=int((alarm[0] if len(alarm) else z.argmax())+REF+HIST)
        rows.append(dict(id=str(group[j]),classe=int(y[j]),type=str(raw['type'][j]),score=v[i],
            alerte=int(bool(len(alarm))),issue=('V' if bool(len(alarm))==bool(y[j]) else 'F')+('P' if len(alarm) else 'N'),
            indice=t,delai_s=int(times[j,t]) if y[j] and len(alarm) else None,
            temps_s=times[j].tolist(),scores=p[i].tolist()))
    pd.DataFrame(rows).to_csv(d/'predictions.csv',index=False)
    (d/'traces.json').write_text(json.dumps(rows,ensure_ascii=False))
    graphiques(y[c],p,tab,th,d)
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':run()
