"""Execute in the original Colab session, after experiments, without training.

Download this script and run: %run /content/export_colab.py
It searches the IPython namespace for already fitted compatible pipelines.
The original notebook and scientific files are never edited.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import zipfile

def export_colab(namespace, scientific_root=None, destination='Vigie_export_sans_entrainement.zip'):
    import numpy as np
    import torch
    import sklearn
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if scientific_root is None:
        scientific_root = next((p for p in [Path('Vigie'), Path('.'), Path('/content/Vigie')] if (p/'modele.py').is_file()), None)
    if scientific_root is None:
        raise FileNotFoundError('Dossier scientifique introuvable. Appeler export_colab(globals(), scientific_root="/chemin/Vigie").')
    scientific_root = Path(scientific_root)
    target = Path(destination)
    pipelines = []; seen = set()
    for name, obj in list(namespace.items()):
        if not isinstance(obj, Pipeline) or id(obj) in seen or len(obj.steps) != 2:
            continue
        scaler, classifier = [step[1] for step in obj.steps]
        if not isinstance(scaler, StandardScaler) or not isinstance(classifier, LogisticRegression):
            continue
        if not all(hasattr(classifier, a) for a in ['coef_', 'classes_', 'intercept_']):
            continue
        if classifier.coef_.shape != (1, 72) or classifier.classes_.tolist() != [0, 1]:
            continue
        if not scaler.with_mean or not scaler.with_std or getattr(scaler, 'n_features_in_', None) != 72:
            continue
        seen.add(id(obj))
        pipelines.append((name, {'format':'vigie-local-logistic-v1', 'classes':[0,1],
                               'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
                               'coef':classifier.coef_[0].tolist(),'intercept':classifier.intercept_.tolist(),
                               'source_variable':name}))
    manifest = {'format':'vigie-export-v1','exported_utc':datetime.now(timezone.utc).isoformat(),
                'python':platform.python_version(),'torch':torch.__version__,'sklearn':sklearn.__version__,
                'cuda_available_at_export':torch.cuda.is_available(),
                'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'notice':'Le matériel présent au moment de cet export ne prouve pas le matériel utilisé pour calculer les résultats copiés.',
                'training_executed_by_exporter':False,'models':[],'files':[]}
    allow = ['modele.py','changements.py','experience.py','robustesse.py','sources.json','versions.txt','donnees.npz','changements.npy','Vigie_Colab.ipynb']
    files = [scientific_root/n for n in allow if (scientific_root/n).is_file()]
    results = scientific_root/'resultats'
    if results.is_dir():
        files += [p for p in sorted(results.iterdir()) if p.is_file() and p.suffix.lower() in ['.json','.csv','.pt','.npy','.png','.jpg']]
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for i, (name, payload) in enumerate(pipelines):
            path = f'models/local_model_{i}.json'
            z.writestr(path,json.dumps(payload,ensure_ascii=False,allow_nan=False))
            manifest['models'].append({'variable':name,'path':path})
        for path in files:
            relative = 'science/'+path.relative_to(scientific_root).as_posix()
            z.write(path,relative)
            manifest['files'].append({'path':relative,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        manifest['missing'] = [] if pipelines else ['Aucun pipeline local entraîné compatible trouvé en mémoire. Un modèle local défini uniquement dans run() est perdu après son retour si ses poids ne sont pas sauvegardés.']
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    print(f'Export créé : {target.resolve()} ; {len(pipelines)} modèle(s) local(aux) sauvegardé(s). Aucun entraînement lancé.')
    for message in manifest['missing']:print('ATTENTION : '+message)
    return target

if __name__ == '__main__':
    try:
        namespace = get_ipython().user_ns
    except (NameError, AttributeError):
        namespace = globals()
    archive = export_colab(namespace)
    try:
        from google.colab import files
        files.download(str(archive))
    except ImportError:
        pass
