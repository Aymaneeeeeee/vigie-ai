"""Inspect an exported bundle and optionally activate a score-verified numeric model.

Default: read-only validation. Scientific originals are never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import ROOT, SCI, rows
from backend.local_model import parameters, predict_features, PATH

def validate(bundle, candidate=0, activate=False):
    with zipfile.ZipFile(bundle) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Archive contenant des entrées dupliquées.')
        info=z.getinfo('manifest.json')
        if info.file_size>2*1024*1024:raise ValueError('Manifeste trop volumineux.')
        manifest=json.loads(z.read(info))
        if manifest.get('format')!='vigie-export-v1':raise ValueError('Format d’export inconnu.')
        models=manifest.get('models',[])
        if not 0<=candidate<len(models):raise ValueError('Aucun modèle local à cet indice dans l’archive. Les fichiers de résultats seuls ne contiennent pas ses poids.')
        info=z.getinfo(models[candidate]['path'])
        if info.file_size>1024*1024:raise ValueError('Modèle numérique trop volumineux.')
        payload=json.loads(z.read(info));parameters(payload)
        # Do not extract or execute files from the archive. Verify against known local features.
        raw=np.load(SCI/'donnees.npz',allow_pickle=False)
        x=np.load(SCI/'changements.npy',allow_pickle=False)
        p=predict_features(x[raw['split']=='test'],payload)
        expected=np.array([r['scores'] for r in rows('local')])
        if p.shape!=expected.shape:raise ValueError('Dimensions des prédictions incompatibles.')
        gap=float(abs(p-expected).max())
        if not np.isfinite(gap) or gap>1e-5:
            raise ValueError(f'Les poids ne reproduisent pas les scores de l’expérience fournie (écart maximal {gap:.8g}). Ils doivent être intégrés comme une expérience distincte.')
        # Also verify scores end-to-end on the four real RGB examples.
        from changements import descripteurs
        differences=[]
        for kind in ['VP','VN','FP','FN']:
            ref=json.loads((SCI/'resultats'/f'{kind}.json').read_text(encoding='utf-8'))
            record=next(r for r in rows('local') if r['id']==ref['id'] and r['classe']==ref['classe'])
            actual=predict_features(descripteurs(np.load(SCI/'resultats'/f'{kind}.npy',allow_pickle=False))[None],payload)[0]
            differences.append(float(abs(actual-np.array(record['scores'])).max()))
        if max(differences)>1e-4:raise ValueError('Les poids ne reproduisent pas les quatre exemples RGB. Prétraitement ou modèle différent.')
        receipt={'verified':True,'source_archive_sha256':hashlib.sha256(Path(bundle).read_bytes()).hexdigest(),
                 'max_score_difference':gap,'rgb_max_score_difference':max(differences),
                 'recorded_scores_sha256':hashlib.sha256((SCI/'resultats'/'comparaison.csv').read_bytes()).hexdigest(),
                 'activated':activate,'notice':'Vérification d’interopérabilité avec l’expérience existante, sans entraînement.'}
    if activate:
        PATH.parent.mkdir(exist_ok=True)
        temporary=PATH.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8');temporary.replace(PATH)
        (PATH.parent/'local_model_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    return receipt

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('bundle');parser.add_argument('--candidate',type=int,default=0);parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    try:print(json.dumps(validate(args.bundle,args.candidate,args.activate),ensure_ascii=False,indent=2))
    except (ValueError,KeyError,FileNotFoundError,zipfile.BadZipFile) as exc:parser.exit(1,str(exc)+'\n')
