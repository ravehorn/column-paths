"""Reference-space checks for T2 only. The masks are weak, not a CT truth set."""
from pathlib import Path
import numpy as np
from PIL import Image
import lanes


def tally(arr):
    """Report unknown (0) and ignored stroke edges (6) even when the denominator is zero."""
    counts=np.bincount(arr.ravel(),minlength=7)
    if len(counts)>7:
        raise ValueError('This evaluator expects the 7-class nerln mask')
    return dict(n=int(arr.size),gap=int(counts[3]),ink=int(counts[1]),
                white=int(counts[[2,4,5]].sum()),unknown=int(counts[0]),ignored=int(counts[6]))


def span(points,block):
    a=points[0,1]-(block-1)*.5
    b=points[-1,1]+(block+1)*.5
    return np.arange(int(np.ceil(a)),int(np.ceil(b)))


def along(mask,x,y):
    # All tested methods use the identical rounding and valid-pixel policy.
    idx=np.floor(x+.5).astype(int)
    if not ((idx>=0)&(idx<mask.shape[1])&(y>=0)&(y<mask.shape[0])).all():
        raise ValueError('Path leaves image')
    return tally(mask[y,idx])


def reference_x(band,seed):
    """Straight projection valley in ±24 cells, independent of path movement."""
    cols=np.flatnonzero(abs(band.locate(np.arange(band.shape[1]))-seed)<=24*band.block)
    density=band.ink.mean(axis=0)
    i=min(cols,key=lambda j:(density[j],abs(band.locate(j)-seed),j))
    return float(band.locate(i))


def evaluate(root,records):
    summary={}
    for path in sorted((Path(root)/'labels').glob('w*.png')):
        key=path.stem
        rec=records[key]
        mask=np.asarray(Image.open(path))
        if mask.ndim!=2 or tuple(rec['shape'])!=mask.shape:
            raise ValueError(f'T2 registration mismatch in {key}')
        summary[key]=dict(area=tally(mask),candidates=[])
        if not rec['dynamic'] and not rec['straight']:
            continue
        band=lanes.features(np.asarray(Image.open(Path(root)/'t2'/(key+'.jpg'))))
        arms={name:{q['anchor']:q for q in rec[name]} for name in ('dynamic','straight')}
        for seed in sorted(set(arms['dynamic'])|set(arms['straight'])):
            row=dict(anchor=seed,full={},paired={})
            lines={}
            for name in arms:
                if seed not in arms[name]:
                    continue
                q=arms[name][seed]
                pts=np.array(q['pixels'])
                lines[name]=pts
                y=span(pts,band.block)
                if len(y)!=q['length']:
                    raise ValueError('Grid step mismatch')
                row['full'][name]=along(mask,np.interp(y,pts[:,1],pts[:,0]),y)
            if len(lines)==2:
                y=np.intersect1d(*[span(t,band.block) for t in lines.values()])
                for name,pts in lines.items():
                    row['paired'][name]=along(mask,np.interp(y,pts[:,1],pts[:,0]),y)
                valley=reference_x(band,seed)
                row['projection_x']=valley
                row['paired']['projection']=along(mask,np.full(len(y),valley),y)
                # All selected seeds admit the full search radius, thus S is also the midpoint.
                assert np.all(lines['straight'][:,0]==seed)
            summary[key]['candidates'].append(row)
    return summary


def aggregate(rows,mode,key):
    fields='n gap ink white unknown ignored'.split()
    return {f:sum(s[mode].get(key,{}).get(f,0) for s in rows) for f in fields}


if __name__=='__main__':
    import sys,json
    root=Path(sys.argv[1])
    out=evaluate(root,json.loads((root/'eval-t2.json').read_text()))
    (root/'reference.json').write_text(json.dumps(out,indent=2))
    for k,v in out.items():
        w=v['candidates']
        print(k,'rows',len(w),'ref area',round(v['area']['gap']*.0019192**2,2),'cm²')
        if not w: continue
        for mode,methods in [('full',['dynamic','straight']),('paired',['dynamic','straight','projection'])]:
            for method in methods:
                report=aggregate(w,mode,method)
                print(' ',mode,method,*[str(f)+'='+str(t) for f,t in report.items()])
