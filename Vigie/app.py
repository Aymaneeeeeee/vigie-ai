"""Interface locale. Lancer depuis la racine avec python -m streamlit run app.py."""
from pathlib import Path
import json,subprocess,tempfile
import numpy as np
import pandas as pd
import streamlit as st
import torch
from modele import features,backbone,scores,gradcam,Detecteur,DEVICE,HIST,REF
from experience import persistance

D=Path(__file__).resolve().parent/'resultats'
st.set_page_config(page_title='Vigie · Sujet 15',page_icon='🌲',layout='wide')
st.caption('VISION PAR ORDINATEUR    /    SUJET 15')
st.title('Détection précoce de fumée')
st.write("Un score par instant, une décision par extrait. Prototype pédagogique pour caméra fixe.")
summary=json.loads((D/'bilan.json').read_text())
selected=summary['equilibre']['seuil']
threshold=st.sidebar.slider('Seuil de confirmation',.01,.99,float(selected),.01)
st.sidebar.write(f'Seuil fixé en validation : {selected:.2f}. Deux scores consécutifs sont nécessaires.')
st.sidebar.warning("Ne pas utiliser pour la sécurité des personnes ou des biens.")
st.sidebar.caption("Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/).")
st.sidebar.caption("HPWREN data are not intended to be used as a decision-making tool, or as a replacement for such tools.")
st.sidebar.markdown('[Dewangan et al. (2022)](https://doi.org/10.3390/rs14041007) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)')

@st.cache_resource
def load():
    m=Detecteur().to(DEVICE)
    m.load_state_dict(torch.load(D/'detecteur.pt',weights_only=True,map_location=DEVICE))
    return backbone(),m.eval()

@st.cache_data(max_entries=2,show_spinner='Analyse de la séquence…')
def infer(frames):
    net,m=load()
    with torch.no_grad():
        z=torch.tensor(features(net,frames),device=DEVICE,dtype=torch.float32)
        return scores(m,z[None]).sigmoid().cpu().numpy().astype(float)

def decode(blob,step):
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'source.mp4'; f.write_bytes(blob)
        cmd=['ffmpeg','-v','error','-protocol_whitelist','file,pipe','-i',str(f),'-an',
             '-vf',f'fps=1/{step}:start_time=0:round=up,scale=384:216:flags=area',
             '-frames:v','241','-f','rawvideo','-pix_fmt','rgb24','-']
        data=subprocess.check_output(cmd,stderr=subprocess.PIPE,timeout=150)
        return np.frombuffer(data,dtype=np.uint8).reshape(-1,216,384,3)

a,b=st.tabs(['Analyser une séquence','Résultats FIgLib'])
with b:
    df=pd.read_csv(D/'seuils_test.csv')
    row=df.iloc[(df.seuil-threshold).abs().argmin()]
    for col,key in zip(st.columns(4),['VP','FP','FN','VN']):col.metric(key,int(row[key]))
    st.caption('Le trait vertical des courbes reste fixé au seuil de validation.')
    st.image(str(D/'courbes.png'))
    st.dataframe(pd.read_csv(D/'predictions.csv')[['id','classe','type','score']].assign(alerte=lambda z:z.score>=threshold),hide_index=True)
with a:
    choices={k:label for k,label in [('VP','Panache détecté'),('FP','Fausse alarme'),('FN','Panache manqué'),('VN','Scène sans alerte')] if (D/(k+'.npy')).exists()}
    choices['video']='Importer une vidéo'
    key=st.selectbox('Exemple au seuil de validation ou nouvelle vidéo',list(choices),format_func=choices.get)
    if key=='video':
        st.info("Utiliser une caméra fixe et commencer par trois vues sans fumée. Le modèle a été entraîné à une image par minute. Les cadences différentes sont exploratoires.")
        step=st.selectbox('Secondes entre deux vues',[60,30,10,5,2,1])
        f=st.file_uploader('Vidéo locale',type=['mp4','mov','mkv','avi','webm'])
        if f is None: st.stop()
        try: frames=decode(f.getvalue(),step)
        except (subprocess.SubprocessError,OSError,ValueError):
            st.error("Décodage impossible. Vérifier FFmpeg et le format vidéo.");st.stop()
        if len(frames)<8:st.warning("Il faut au moins huit vues. Diminuer l’intervalle ou utiliser un extrait plus long.");st.stop()
        if len(frames)>240:st.warning("Analyse limitée aux 240 premières vues.");frames=frames[:240]
        seconds=np.arange(len(frames))*step
    else:
        frames=np.load(D/(key+'.npy'))
        r=json.loads((D/(key+'.json')).read_text())
        st.caption(r['id'])
        seconds=np.array(r['temps_s'])-r['temps_s'][0]
    p=infer(frames)
    z=persistance(p)[0]
    hits=np.where(z>=threshold)[0]
    j=int((hits[0] if len(hits) else z.argmax())+REF+HIST)
    left,right=st.columns([1,1.6])
    with left:
        st.metric('Score maximal confirmé',f'{z.max():.3f}')
        if len(hits):st.warning(f'À examiner · première alerte à {seconds[j]} s du début')
        else:st.info("Aucune alerte confirmée sur cet extrait.")
        st.caption("Le score mesure un signal appris. Ce n’est pas une probabilité calibrée d’incendie.")
    with right:
        st.line_chart(pd.DataFrame({'Score':p[0],'Seuil':threshold},index=pd.Index(seconds[REF+HIST-1:],name='Secondes')),height=225)
    st.subheader('Pourquoi ce score ?')
    st.caption('Première confirmation ou, sans alerte, meilleure paire. Grad-CAM explique la dernière image de cette paire.')
    net,m=load()
    cam=gradcam(net,m,frames,j)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,2.6),layout='constrained')
    for ax,frame,title in zip(axes,[frames[0],frames[j],frames[j]],['Référence',f'Vue à {seconds[j]} s','Grad-CAM']):
        ax.imshow(frame);ax.axis('off');ax.set_title(title)
    axes[2].imshow(cam,cmap='inferno',alpha=.55,extent=(-.5,383.5,215.5,-.5),interpolation='bilinear',vmin=0,vmax=1)
    st.pyplot(fig);plt.close(fig)
