"""Reproduce the external two-dimensional comparison, if explicitly requested.

Supply a local, reviewed copy of kimdooo-a/ink-same-winding
c4e106d1ac258d904019224e25cd09d0edc2d210 / ink_same_winding.py.
The default detector and reviewer do not require or run any of this file.
"""
import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from lift import Surface
from masks import along

PIN='f004b17bd1ac67ffba3553faf2353eaefba5f365848536a03fe5a191e4d8e59e'


def comparison_functions(path):
    source=Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest()!=PIN:
        raise ValueError('The comparison requires the exact pinned, reviewed source.')
    # The only imported subset is their pure 1D filtering and gap method,
    # lines 122-262, including Feature and Params. No disk or CLI routines.
    text='\n'.join(source.decode('utf-8').splitlines()[121:262])
    scope=dict(np=np,ndi=ndi,find_peaks=find_peaks,dataclass=dataclass,field=field)
    exec(compile(text,'pinned_gap_methods','exec'),scope)
    return scope['detect_gaps'],scope['Params']


def benchmark(image_path,folder,methods):
    detect,options=methods
    x,y,z=Surface.open(folder).axes
    active=np.ones(x.shape,bool)
    for channel in (x,y,z):
        active&=np.isfinite(channel)&(channel>0)
    with Image.open(image_path) as im:
        if im.mode!='L':
            raise ValueError('Expected grayscale DS8')
        w,h=im.size
        sy,sx=h/active.shape[0],w/active.shape[1]
        if abs(sy-sx)>.001*sy:
            return dict(reason='Aspect check in baseline',paths=[])
        # Reproduce the baseline mean pooling in float32, in bounded row blocks.
        image=np.asarray(im)
        work=np.empty((h//2,w//2),np.float32)
        for i in range(0,h//2,160):
            q=image[2*i:min(h//2*2,2*i+320),:2*(w//2)].astype(np.float32)/255
            work[i:i+len(q)//2]=q.reshape(-1,2,w//2,2).mean(axis=(1,3))
        del image
    v=(np.arange(work.shape[0])*(2/sy)).astype(int)
    u=(np.arange(work.shape[1])*(2/sx)).astype(int)
    # Explicit --ink-px-um 19.192, with their default --work-downsample 2.
    size_mm=2*19.192/1000
    mask=ndi.binary_erosion(active[np.ix_(v,u)],iterations=int(1/size_mm))
    candidates=detect(work,mask,options(px_mm=size_mm))[0]
    output=[dict(pixels=(g.uv*2).tolist(),confidence=g.confidence) for g in candidates if not g.info['edge_margin']]
    return dict(paths=output,removed_edges=len(candidates)-len(output))


def summarize(mask,paths):
    """The same exact integer center range for every method, with no end padding."""
    rows=[]
    for path in paths:
        p=np.asarray(path['pixels'],float)
        y=np.arange(np.ceil(p[0,1]),np.floor(p[-1,1])+1,dtype=int)
        x=np.interp(y,p[:,1],p[:,0])
        value=along(mask,x,y)
        value['span']=int(y[-1]-y[0]+1)
        value['median_x']=float(np.median(x))
        rows.append(value)
    return rows


def run(root,source):
    root=Path(root)
    methods=comparison_functions(source)
    ours=json.loads((root/'eval-t2.json').read_text())
    out={}
    for filename in sorted((root/'labels').glob('w*.png')):
        w=filename.stem
        external=benchmark(root/'t2'/(w+'.jpg'),root/'geoms'/'t2'/w,methods)
        mask=np.asarray(Image.open(filename))
        arms=dict(P=external['paths'],S=ours[w]['straight'],D=ours[w]['dynamic'])
        scores={a:summarize(mask,q) for a,q in arms.items()}
        record=dict(scores=scores,external=external)
        out[w]=record
        print(w,external.get('reason') or 'ran',
              *(str(a)+' '+str([(s['gap'],s['ink']+s['white'],s['n']) for s in r]) for a,r in scores.items()),flush=True)
        del mask
    (root/'published.json').write_text(json.dumps(out,indent=2))
    return out


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('root')
    args.add_argument('--reviewed-source',required=True)
    opt=args.parse_args()
    run(opt.root,opt.reviewed_source)
