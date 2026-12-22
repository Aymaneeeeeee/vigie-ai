"""Portable numeric adapter for an exported fitted StandardScaler + LogisticRegression.

No pickle deserialization and no training. Activation is performed by the bundle
importer only after comparison with the recorded scientific predictions.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from .core import ROOT

PATH = ROOT / 'artifacts' / 'local_model.json'

def parameters(payload):
    if payload.get('format') != 'vigie-local-logistic-v1' or payload.get('classes') != [0, 1]:
        raise ValueError('Format ou classes du modèle local incompatibles.')
    output = {}
    for name, shape in [('mean', (72,)), ('scale', (72,)), ('coef', (72,)), ('intercept', (1,))]:
        value = np.array(payload.get(name), dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Paramètre local invalide : {name}.')
        output[name] = value
    if np.any(output['scale'] <= 0):
        raise ValueError('Échelles de normalisation non positives.')
    return output

def predict_features(features, payload):
    from changements import vecteurs
    params = parameters(payload)
    x = vecteurs(np.asarray(features)).copy()
    # StandardScaler preserves floating input dtype at each in-place operation.
    x -= params['mean']
    x /= params['scale']
    return expit(x @ params['coef'] + params['intercept'][0])

def infer_local(frames):
    from changements import descripteurs
    if not PATH.is_file():
        raise FileNotFoundError('Poids locaux absents. Importer un export Colab vérifié avant cette inférence.')
    payload = json.loads(PATH.read_text(encoding='utf-8'))
    return predict_features(descripteurs(frames)[None], payload)[0].tolist()

def available():
    try:
        parameters(json.loads(PATH.read_text(encoding='utf-8')))
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
