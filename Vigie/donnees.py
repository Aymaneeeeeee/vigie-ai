"""Les index publiés fournissent les horodatages en secondes de chaque image."""
from pathlib import Path
import subprocess as sp
import tempfile,json,urllib.request,shutil
import numpy as np
from modele import indices,features,backbone

def reconstruire(item,cache):
    fn=cache/(item['id']+'.npy')
    if not fn.exists():
        with tempfile.TemporaryDirectory() as tmp:
            media=Path(tmp)/'source.mp4'
            if not item['url'].startswith('https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/'):
                raise ValueError('Source inattendue')
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(item['url'],timeout=120) as r, media.open('wb') as out:
                        shutil.copyfileobj(r,out)
                    raw=sp.check_output(['ffmpeg','-loglevel','error','-threads','2','-i',str(media),
                        '-filter_threads','1','-vf','scale=384:216:flags=area','-vsync','0',
                        '-f','rawvideo','-pix_fmt','rgb24','-'])
                    rgb=np.frombuffer(raw,np.uint8).reshape(-1,216,384,3)
                    if len(rgb)!=len(item['offsets']):raise ValueError('La source a changé')
                    break
                except Exception:
                    if attempt==2:raise
            np.save(fn,rgb[indices(item['offsets'])])
    return np.load(fn,allow_pickle=False)

def assembler(items,emb,path='donnees.npz'):
    assert len({i['id'][:8] for i in items})==len(items)
    fields={k:[] for k in ['group','split','y','times','type','x']}
    for item,x in zip(items,emb,strict=True):
        offsets=np.array(item['offsets'])
        for y,ix in enumerate(indices(offsets)):
            fields['group'].append(item['id']); fields['split'].append(item['split'])
            fields['y'].append(y); fields['times'].append(offsets[ix])
            fields['type'].append('panache' if y else item['scene'])
            fields['x'].append(x[y])
    np.savez_compressed(path,**fields)

def collecter():
    from concurrent.futures import ThreadPoolExecutor
    cache=Path('cache');cache.mkdir(exist_ok=True)
    items=json.loads(Path('sources.json').read_text(encoding='utf8'))
    net=backbone()
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(reconstruire,i,cache) for i in items]
        emb=[]
        for i,job in enumerate(jobs):
            x=job.result()
            emb.append(np.stack([features(net,f) for f in x]))
            print(i+1,'/',len(items),items[i]['id'],flush=True)
    assembler(items,emb)

if __name__=='__main__':collecter()
