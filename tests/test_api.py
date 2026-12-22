import os
import tempfile
os.environ['VIGIE_DATA']=tempfile.mkdtemp(prefix='vigie-tests-')
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.core import decision, metrics, read_json, RESULTS, rows, infer
from backend.main import app

client=TestClient(app)

def test_confirmation_is_causal_and_inclusive():
    assert not decision([.1,.9,.1],.5)['alerte']
    assert decision([.5,.5],.5,list(range(8)))['premiere_alerte_s']==7
    assert decision([.2,.8,.6,.3],.5)['score']==.6

@pytest.mark.parametrize('model,file',[('lstm','bilan.json'),('local','comparaison.json')])
def test_recorded_metrics_reproduce_exactly(model,file):
    ref=read_json(RESULTS/file)['equilibre'];m=metrics(model,ref['seuil'])
    for key in ['VP','VN','FP','FN','exactitude','precision','rappel','f1']:
        assert m[key]==pytest.approx(ref[key])
    assert len(m['extraits'])==42

def test_model_records_align():
    assert [(r['id'],r['classe']) for r in rows('lstm')]==[(r['id'],r['classe']) for r in rows('local')]

def test_health_and_errors():
    assert client.get('/api/health').json()['status']=='ok'
    assert client.get('/api/models').json()[1]['inference'] is False
    assert client.get('/api/metrics?model=invalid').status_code==422
    assert client.get('/api/metrics?threshold=2').status_code==422
    assert client.get('/api/demos/unknown/frame/0').status_code==404
    assert client.get('/api/demos/VP/frame/25').status_code==404
    assert client.get('/api/analyses/unknown').status_code==404

def test_archive_images_and_scores():
    assert len(client.get('/api/demos').json())==4
    assert client.get('/api/demos/VP/frame/7').headers['content-type']=='image/jpeg'
    assert len(client.get('/api/demos/FP/scores?model=local').json()['scores'])==14

def test_upload_validation():
    assert client.post('/api/analyses',files={'file':('test.mp4',b'123')}).status_code==422
    assert client.post('/api/analyses',files={'file':('test.txt',b'123')},data={'reference_clean':'true'}).status_code==415

def test_xai_validation():
    assert client.post('/api/xai').status_code==422
    assert client.post('/api/xai?kind=VP&index=200').status_code==422

def test_actual_lstm_and_gradcam():
    import torch
    from backend.core import load_model
    frames=np.load(RESULTS/'VP.npy',allow_pickle=False)
    scores=infer(frames)
    assert len(scores)==14 and np.isfinite(scores).all()
    assert all(0<=p<=1 for p in scores)
    _,model=load_model()
    cudnn_enabled=torch.backends.cudnn.enabled
    response=client.post('/api/xai?kind=VP&index=7')
    assert response.status_code==200,response.text
    assert response.json()['overlay'].startswith('data:image/jpeg;base64,')
    assert not model.training
    assert torch.backends.cudnn.enabled==cudnn_enabled
