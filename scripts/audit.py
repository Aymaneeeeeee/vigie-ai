"""Inventory and integrity verification of every supplied scientific file."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import SCI,ROOT,RESULTS,infer,read_json

inventory=[]
for path in sorted(SCI.rglob('*')):
    if path.is_file() and '__pycache__' not in path.parts:
        inventory.append({'path':str(path.relative_to(ROOT)).replace('\\','/'),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
archive=ROOT.parent/'Projet_Vigie.zip'
matches=[]
if archive.exists():
    with zipfile.ZipFile(archive) as z:
        for entry in inventory:
            name=entry['path']
            possible=[n for n in z.namelist() if n==name or n.endswith('/'+name)]
            matches.append({'path':name,'archive_match':bool(possible) and hashlib.sha256(z.read(possible[0])).hexdigest()==entry['sha256']})
notebook=read_json(SCI/'Vigie_Colab.ipynb')
cells=[c for c in notebook['cells'] if c['cell_type']=='code']
raw=np.load(SCI/'donnees.npz',allow_pickle=False)
reproduction=[]
for kind in ['VP','VN','FP','FN']:
    frames=np.load(RESULTS/f'{kind}.npy',allow_pickle=False)
    actual=np.array(infer(frames));recorded=np.array(read_json(RESULTS/f'{kind}.json')['scores'])
    reproduction.append({'issue':kind,'max_absolute_score_difference':float(abs(actual-recorded).max()),'n_scores':len(actual)})
result={'scientific_files':inventory,'archive_integrity':matches,'notebook':{'code_cells':len(cells),'cells_with_saved_outputs':sum(bool(c.get('outputs')) for c in cells),'cells_with_execution_count':sum(c.get('execution_count') is not None for c in cells)},
        'dataset':{'keys':raw.files,'x_shape':list(raw['x'].shape),'splits':{s:int((raw['split']==s).sum()) for s in ['train','val','test']},'dates':{s:len(set(raw['group'][raw['split']==s])) for s in ['train','val','test']}},
        'actual_reproduction':reproduction,'missing':['Vigie_T4.zip (le dossier fourni provient de Projet_Vigie.zip)','Poids sérialisés de la régression logistique','Sorties et résultats GPU du notebook final'],
        'available_model':'resultats/detecteur.pt · EfficientNet-B0 + projection + LSTM · seuil équilibré 0,21',
        'second_method':'changements.py · statistiques locales + StandardScaler + LogisticRegression · seuil équilibré 0,46 · scores test disponibles, poids absents'}
(ROOT/'docs'/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['scientific_files','archive_integrity']},ensure_ascii=True,indent=2))
print('Scientific files identical to supplied archive:',all(i['archive_match'] for i in matches),'files:',len(matches))
