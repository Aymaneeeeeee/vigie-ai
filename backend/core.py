"""Read-only scientific adapters. No training is imported or executed."""
from pathlib import Path
from functools import lru_cache
import csv
import json
import sys
import ast
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
SCI = ROOT / 'Vigie'
RESULTS = SCI / 'resultats'
sys.path.insert(0, str(SCI))

def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f'Fichier scientifique indisponible : {path.name}')
    return json.loads(path.read_text(encoding='utf-8'))

def decision(scores, threshold, times=None):
    p = np.asarray(scores, dtype=float)
    if len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Au moins deux scores finis sont nécessaires.')
    pairs = np.minimum(p[:-1], p[1:])
    hits = np.flatnonzero(pairs >= threshold)
    index = int(hits[0] + 7) if len(hits) else None
    return dict(score=float(pairs.max()), alerte=bool(len(hits)), indice=index,
                premiere_alerte_s=float(times[index]) if index is not None and times is not None else None)

@lru_cache
def rows(model):
    base = read_json(RESULTS / 'traces.json')
    if model == 'lstm':
        return base
    if model != 'local':
        raise ValueError('Modèle inconnu.')
    with (RESULTS / 'comparaison.csv').open(encoding='utf-8', newline='') as f:
        other = list(csv.DictReader(f))
    if len(other) != len(base):
        raise ValueError('Les deux fichiers de prédictions ne sont pas alignés.')
    output = []
    for a, b in zip(base, other):
        if a['id'] != b['id'] or a['classe'] != int(b['classe']):
            raise ValueError('Identité des extraits incohérente.')
        output.append({**a, 'scores': ast.literal_eval(b['scores'])})
    return output

def metrics(model, threshold):
    data = rows(model)
    labels = np.array([r['classe'] for r in data])
    decisions = [decision(r['scores'], threshold, r['temps_s']) for r in data]
    preds = np.array([d['alerte'] for d in decisions])
    score = np.array([d['score'] for d in decisions])
    tp = int(((labels == 1) & preds).sum()); tn = int(((labels == 0) & ~preds).sum())
    fp = int(((labels == 0) & preds).sum()); fn = int(((labels == 1) & ~preds).sum())
    fpr, tpr, _ = roc_curve(labels, score)
    precision, recall, _ = precision_recall_curve(labels, score)
    errors = [{**r, **d, 'issue': ('V' if d['alerte'] == bool(r['classe']) else 'F') + ('P' if d['alerte'] else 'N')}
              for r, d in zip(data, decisions)]
    groups = []
    for kind in sorted(set(r['type'] for r in data)):
        group = [r for r in errors if r['type'] == kind]
        groups.append(dict(type=kind, total=len(group), FP=sum(r['issue']=='FP' for r in group), FN=sum(r['issue']=='FN' for r in group)))
    return dict(model=model, seuil=threshold, VP=tp, VN=tn, FP=fp, FN=fn,
                exactitude=(tp+tn)/len(data), precision=tp/max(1,tp+fp), rappel=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), auc=float(roc_auc_score(labels,score)), ap=float(average_precision_score(labels,score)),
                roc=[dict(x=float(x),y=float(y)) for x,y in zip(fpr,tpr)],
                pr=[dict(x=float(x),y=float(y)) for x,y in zip(recall,precision)],
                contextes=groups, extraits=errors, provenance='Scores de test précalculés · exploration après évaluation')

@lru_cache
def load_model():
    import torch
    from modele import Detecteur, DEVICE, backbone
    path = RESULTS / 'detecteur.pt'
    if not path.is_file():
        raise FileNotFoundError('Poids LSTM detecteur.pt indisponibles.')
    model = Detecteur().to(DEVICE)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=DEVICE))
    return backbone(), model.eval()

def infer(frames):
    import torch
    from modele import features, scores, DEVICE
    if len(frames) < 8:
        raise ValueError('Au moins huit observations sont nécessaires à une alerte confirmée.')
    net, model = load_model()
    with torch.no_grad():
        x = torch.tensor(features(net, frames), dtype=torch.float32, device=DEVICE)
        return scores(model, x[None]).sigmoid().cpu().numpy()[0].astype(float).tolist()
