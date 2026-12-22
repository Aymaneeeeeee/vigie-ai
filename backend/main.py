from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import base64
import io
import json
import os
import sqlite3
import subprocess
import threading
import time
import uuid
import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .core import ROOT, RESULTS, read_json, decision, metrics, rows, infer, load_model
from .local_model import available as local_available, infer_local

DATA = Path(os.environ.get('VIGIE_DATA', str(ROOT / 'runtime')))
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / 'vigie.sqlite3'
POOL = ThreadPoolExecutor(max_workers=1)
MODEL_LOCK = threading.Lock()
STOPS = {}

def connect():
    db = sqlite3.connect(DB, timeout=30)
    db.row_factory = sqlite3.Row
    return db

with connect() as db:
    db.execute('CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, created TEXT, name TEXT, status TEXT, payload TEXT)')
    db.execute("UPDATE analyses SET status='error',payload=? WHERE status IN ('queued','running')", (json.dumps({'error':'Analyse interrompue par le redémarrage du serveur.'}),))

app = FastAPI(title='VIGIE AI', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'], allow_methods=['GET','POST','DELETE'], allow_headers=['*'])

@app.exception_handler(FileNotFoundError)
async def missing(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503, content={'detail': str(exc)})

def update(key, status, payload):
    with connect() as db:
        db.execute('UPDATE analyses SET status=?,payload=? WHERE id=?', (status, json.dumps(payload, ensure_ascii=False), key))

def record(key):
    with connect() as db:
        row = db.execute('SELECT * FROM analyses WHERE id=?',(key,)).fetchone()
    if row is None:
        raise HTTPException(404, 'Analyse introuvable.')
    return {**dict(row), 'payload':json.loads(row['payload'])}

def create(name):
    key = uuid.uuid4().hex
    (DATA / key).mkdir()
    with connect() as db:
        db.execute('INSERT INTO analyses VALUES (?,?,?,?,?)',(key,datetime.now(timezone.utc).isoformat(),name,'queued','{}'))
    return key

def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def decode(path, step):
    cmd = [ffmpeg(),'-v','error','-protocol_whitelist','file,pipe','-i',str(path),'-an','-vf',f'fps=1/{step}:start_time=0:round=up,scale=384:216:flags=area','-frames:v','240','-f','rawvideo','-pix_fmt','rgb24','-']
    result = subprocess.run(cmd,capture_output=True,timeout=180)
    if result.returncode:
        raise ValueError('Vidéo illisible ou codec non pris en charge : '+result.stderr.decode(errors='replace')[-400:])
    return np.frombuffer(result.stdout,dtype=np.uint8).reshape(-1,216,384,3).copy()

def predict(frames, model_id):
    if len(frames)<8:raise ValueError('Au moins huit observations sont nécessaires à une alerte confirmée.')
    return infer_local(frames) if model_id=='local' else infer(frames)

def process(key, step, threshold, source='upload', camera=0, model_id='lstm'):
    try:
        update(key,'running',{'progress':'Acquisition des observations','source':source})
        if source == 'camera':
            cap = cv2.VideoCapture(camera)
            try:
                if not cap.isOpened():
                    raise ValueError('Caméra locale indisponible. Vérifier son indice et les autorisations Windows.')
                frames = []
                start = time.monotonic(); target = start
                while len(frames) < 20 and not STOPS[key].is_set():
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError('Flux caméra interrompu.')
                    now = time.monotonic()
                    if now >= target:
                        frames.append(cv2.cvtColor(cv2.resize(frame,(384,216)),cv2.COLOR_BGR2RGB))
                        target = now + step
                        update(key,'running',{'progress':f'{len(frames)} / 20 observations acquises','source':source})
                        if len(frames) >= 8:
                            with MODEL_LOCK:
                                p = predict(np.array(frames),model_id)
                            update(key,'running',{'progress':f'{len(frames)} / 20 observations acquises','scores':p, **decision(p,threshold,[i*step for i in range(len(frames))]),'temps_s':[i*step for i in range(len(frames))],'seuil':threshold,'hors_distribution':not 50<=step<=70,'source':source})
                    STOPS[key].wait(.05)
                frames = np.array(frames)
            finally:
                cap.release()
        else:
            frames = decode(DATA/key/'source',step)
        with MODEL_LOCK:
            p = predict(frames,model_id)
        times = [i*step for i in range(len(frames))]
        result = {**decision(p,threshold,times), 'scores':p,'temps_s':times,'seuil':threshold,'observations':len(frames),
                  'source':source,'model':model_id,'provenance':'Inférence réelle · '+('Changements locaux + régression logistique' if model_id=='local' else 'EfficientNet-B0 + LSTM'),'hors_distribution':not 50<=step<=70,
                  'limite':'240 observations maximum ; trois vues initiales sans fumée ; caméra fixe.'}
        np.save(DATA/key/'frames.npy',frames)
        update(key,'done',result)
    except Exception as exc:
        update(key,'error',{'error':str(exc),'source':source})
    finally:
        STOPS.pop(key,None)

@app.get('/api/health')
def health():
    return {'status':'ok','application':'VIGIE AI','device':'cuda' if torch.cuda.is_available() else 'cpu','lstm_weights':(RESULTS/'detecteur.pt').exists(),
            'local_weights':local_available(),'gpu_final_results':False,
            'cuda_build':torch.version.cuda,'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

@app.get('/api/models')
def models():
    return [dict(id='lstm',name='EfficientNet-B0 + LSTM',inference=True,summary=read_json(RESULTS/'bilan.json')),
            dict(id='local',name='Changements locaux · régression logistique',inference=local_available(),summary=read_json(RESULTS/'comparaison.json'),
                 reason=None if local_available() else 'Poids non fournis. Comparaison exploratoire à partir des scores enregistrés uniquement.')]

@app.get('/api/metrics')
def performance(model: str=Query('lstm',pattern='^(lstm|local)$'),threshold:float=Query(.21,ge=.01,le=.99)):
    return metrics(model,threshold)

@app.get('/api/tradeoff')
def tradeoff(model:str=Query('lstm',pattern='^(lstm|local)$')):
    data=rows(model)
    score=np.array([decision(r['scores'],.5)['score'] for r in data]); y=np.array([r['classe'] for r in data])
    return [dict(seuil=t/100,FP=float(((score>=t/100)&(y==0)).sum()/(y==0).sum()),FN=float(((score<t/100)&(y==1)).sum()/(y==1).sum())) for t in range(1,100)]

@app.get('/api/demos')
def demos():
    return [{'issue':k,**read_json(RESULTS/f'{k}.json')} for k in ['VP','VN','FP','FN']]

def demo_frames(kind):
    if kind not in ['VP','VN','FP','FN']:
        raise HTTPException(404,'Exemple inconnu.')
    return np.load(RESULTS/f'{kind}.npy',allow_pickle=False)

@app.get('/api/demos/{kind}/frame/{index}')
def frame(kind:str,index:int):
    frames=demo_frames(kind)
    if not 0<=index<len(frames):
        raise HTTPException(404,'Image inconnue.')
    output=io.BytesIO();Image.fromarray(frames[index]).save(output,format='JPEG')
    return Response(output.getvalue(),media_type='image/jpeg')

@app.get('/api/demos/{kind}/cam')
def demo_cam(kind:str):
    demo_frames(kind)
    return FileResponse(RESULTS/f'{kind}.jpg')

@app.get('/api/demos/{kind}/scores')
def demo_scores(kind:str,model:str=Query('lstm',pattern='^(lstm|local)$')):
    demo_frames(kind)
    ref=read_json(RESULTS/f'{kind}.json')
    return next(r for r in rows(model) if r['id']==ref['id'] and r['classe']==ref['classe'])

@app.post('/api/analyses',status_code=202)
def upload(file:UploadFile=File(...),step:float=Form(60,ge=.1,le=3600),threshold:float=Form(.21,ge=.01,le=.99),reference_clean:bool=Form(False),model:str=Form('lstm',pattern='^(lstm|local)$')):
    if not reference_clean:
        raise HTTPException(422,'Confirmer les trois observations initiales sans fumée et la caméra fixe.')
    if Path(file.filename or '').suffix.lower() not in ['.mp4','.mov','.avi']:
        raise HTTPException(415,'Importer une vidéo MP4, MOV ou AVI.')
    if model=='local' and not local_available():raise HTTPException(503,'Poids locaux indisponibles. Importer un export Colab vérifié.')
    key=create(Path(file.filename).name)
    size=0
    try:
        with (DATA/key/'source').open('wb') as out:
            while chunk:=file.file.read(1024*1024):
                size+=len(chunk)
                if size>500*1024*1024:
                    raise HTTPException(413,'La taille maximale est 500 Mo.')
                out.write(chunk)
    except Exception:
        import shutil
        shutil.rmtree(DATA/key,ignore_errors=True)
        with connect() as db:db.execute('DELETE FROM analyses WHERE id=?',(key,))
        raise
    POOL.submit(process,key,step,threshold,model_id=model)
    return {'id':key}

class Camera(BaseModel):
    index:int=Field(0,ge=0,le=8)
    step:float=Field(60,ge=.1,le=3600)
    threshold:float=Field(.21,ge=.01,le=.99)
    reference_clean:bool=False
    model:str=Field('lstm',pattern='^(lstm|local)$')

@app.post('/api/camera',status_code=202)
def camera(body:Camera):
    if not body.reference_clean:
        raise HTTPException(422,'Confirmer le plan fixe et la référence sans fumée.')
    if body.model=='local' and not local_available():raise HTTPException(503,'Poids locaux indisponibles. Importer un export Colab vérifié.')
    if STOPS:
        raise HTTPException(409,'Une acquisition caméra est déjà active.')
    key=create(f'Caméra locale {body.index}');STOPS[key]=threading.Event()
    POOL.submit(process,key,body.step,body.threshold,'camera',body.index,body.model)
    return {'id':key}

@app.post('/api/analyses/{key}/stop')
def stop(key:str):
    record(key)
    if key in STOPS:STOPS[key].set()
    return {'status':'stop demandé'}

@app.get('/api/analyses')
def history():
    with connect() as db:
        records=db.execute('SELECT * FROM analyses ORDER BY created DESC').fetchall()
    return [{**dict(r),'payload':json.loads(r['payload'])} for r in records]

@app.get('/api/analyses/{key}')
def detail(key:str):
    return record(key)

@app.delete('/api/analyses/{key}')
def remove(key:str):
    item=record(key)
    if item['status']=='running':raise HTTPException(409,'Arrêter puis attendre la fin de cette analyse avant suppression.')
    if item['status']=='queued':
        raise HTTPException(409,'Attendre le traitement de cette analyse avant suppression.')
    import shutil
    if len(key)!=32 or any(c not in '0123456789abcdef' for c in key):raise HTTPException(400,'Identifiant incorrect.')
    shutil.rmtree(DATA/key,ignore_errors=True)
    with connect() as db:db.execute('DELETE FROM analyses WHERE id=?',(key,))
    return {'deleted':True}

def encoded_image(a):
    output=io.BytesIO();Image.fromarray(a).save(output,format='JPEG')
    return 'data:image/jpeg;base64,'+base64.b64encode(output.getvalue()).decode()

@app.post('/api/xai')
def xai(key:str|None=None,kind:str|None=None,index:int=Query(7,ge=6,le=239)):
    if kind:
        frames=demo_frames(kind)
    elif key:
        item=record(key)
        if item['status']!='done':raise HTTPException(409,'Analyse non terminée.')
        if item['payload'].get('model')=='local':raise HTTPException(422,'Grad-CAM est disponible pour le LSTM uniquement.')
        frames=np.load(DATA/key/'frames.npy',allow_pickle=False)
    else:raise HTTPException(422,'Choisir une analyse ou un exemple.')
    if index>=len(frames):raise HTTPException(422,'Indice hors séquence.')
    from modele import gradcam
    try:
        with MODEL_LOCK:
            net,model=load_model()
            # cuDNN's eval-mode RNN does not support the backward pass needed
            # by Grad-CAM. Keep eval mode and use native kernels for this call.
            with torch.backends.cudnn.flags(enabled=False):
                cam=gradcam(net,model,frames,index)
        heat=cv2.applyColorMap((cv2.resize(cam,(384,216))*255).astype(np.uint8),cv2.COLORMAP_INFERNO)
        heat=cv2.cvtColor(heat,cv2.COLOR_BGR2RGB)
        overlay=(frames[index]*.47+heat*.53).astype(np.uint8)
        return {'original':encoded_image(frames[index]),'overlay':encoded_image(overlay),'index':index,
                'explanation':'Contribution positive au logit courant, référence et historique fixes. Cette carte ne localise pas un incendie et ne prouve pas une causalité physique.'}
    except Exception as exc:raise HTTPException(503,str(exc)) from exc

if (ROOT/'frontend'/'dist').exists():
    app.mount('/',StaticFiles(directory=ROOT/'frontend'/'dist',html=True),name='frontend')
