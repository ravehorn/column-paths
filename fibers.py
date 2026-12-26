"""Frozen comparison with physical AFV fibers. This is a local geometric
sensitivity check, not a reconstruction, "winding accuracy" or a Villa fit.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from lift import Surface, contiguous

PITCH = 2.399
BOXES = [
    ('A1',11264,3020.980,4113.863,8300.061,9226.055),
    ('A2',11264,4802.482,6016.087,2312.387,3522.043),
    ('A3',11264,7943.511,9473.031,7963.884,9054.272),
    ('B1',13824,3108.545,4079.140,8257.485,9232.249),
    ('B2',13824,4616.964,5649.476,2450.143,3456.963),
    ('B3',13824,7390.775,8541.134,7850.495,8922.932),
]
REGIONS = {site:np.array([[a,b,z],[A,B,z+1536]],float) for site,z,a,A,b,B in BOXES}


def contained(xyz,box):
    return ((xyz>=box[0])&(xyz<box[1])).all(axis=-1)


def candidates(index):
    files={}
    for i,f in enumerate(index['files']):
        z,Z,y,Y,x,X=f['box_zyx']
        hits=[k for k,(lo,hi) in REGIONS.items() if np.all(lo<=[X,Y,Z]) and np.all([x,y,z]<hi)]
        if hits:
            files[i]=hits
    return files


def at_arc(xyz,count):
    d=np.linalg.norm(np.diff(xyz,axis=0),axis=-1)
    if not np.isfinite(d).all() or np.any(d<=0):
        raise ValueError('Need finite positive lengths')
    x=np.r_[0,np.cumsum(d)]
    target=np.linspace(0,x[-1],count)
    return np.stack([np.interp(target,x,v) for v in xyz.T],axis=1)


def clips(xyz,box):
    # The full source line may leave and reenter this ROI. Never interpolate across a break.
    ok=contained(xyz,box)&np.isfinite(xyz).all(axis=1)
    dx=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    for s in contiguous(ok,np.isfinite(dx)&(dx<=96)):
        points=xyz[s]
        if len(points)<3:
            continue
        length=dx[s.start:s.stop-1].sum()
        if length<192:
            continue
        pts=points[np.r_[True,dx[s.start:s.stop-1]>0]]
        if len(np.unique(pts,axis=0))>=3:
            yield float(length),at_arc(pts,16)


def load_fibers(root):
    import pyarrow.parquet as pq
    base=Path(root)/'baseline'
    source=(base/'fiber-index.json').read_bytes()
    if hashlib.sha256(source).hexdigest()!='126bc056750a2d3071918cb248e1455efb01f047c4ce41a73a13d1dc8a017586':
        raise ValueError('Wrong AFV index')
    ix=json.loads(source)
    chosen=candidates(ix)
    groups={k:{} for k in REGIONS}
    for i,S in chosen.items():
        f=ix['files'][i]
        filename=base/f['path']
        if hashlib.sha256(filename.read_bytes()).hexdigest()!=f['sha256']:
            raise ValueError(f'Shard checksum mismatch at {i}')
        p=pq.ParquetFile(filename)
        if p.metadata.num_rows!=f['rows']:
            raise ValueError('Parquet volume mismatch')
        for chunk in p.iter_batches(batch_size=512,columns=['id','family','points'],use_threads=False):
            coords=chunk.column(2)
            xyz=coords.values.to_numpy().reshape(-1,3)
            lengths=coords.offsets.to_numpy()//3
            if len(xyz)!=lengths[-1] or lengths[0]!=0:
                raise ValueError('Expected unsliced records')
            ids=chunk.column(0).to_numpy()
            families=chunk.column(1).to_pylist()
            for site in S:
                box=REGIONS[site]
                hit=np.flatnonzero(contained(xyz,box))
                if not len(hit):
                    continue
                rows=np.unique(np.searchsorted(lengths[1:],hit,side='right'))
                for row in rows:
                    identifier=int(ids[row])
                    family=families[row]
                    if family not in ('H','V'):
                        raise ValueError('Unknown trace family')
                    pts=xyz[lengths[row]:lengths[row+1]]
                    for total,run in clips(pts,box):
                        if total>groups[site].get(identifier,(-1,))[0]:
                            groups[site][identifier]=(total,family,run)
    return groups,chosen


def common(strips):
    """Match both arms in z. Require monotone support and a minimum 192-voxel overlap."""
    oriented={}
    for key,xyz in strips.items():
        z=xyz[:,2]
        if np.all(np.diff(z)<0):
            xyz=xyz[::-1]
        elif not np.all(np.diff(z)>0):
            raise ValueError(f'Nonmonotone strip {key}')
        oriented[key]=xyz
    start=max(a[0,2] for a in oriented.values())
    stop=min(a[-1,2] for a in oriented.values())
    if stop-start<192:
        raise ValueError('Insufficient common z support')
    stations=np.linspace(start,stop,8)
    return {k:np.column_stack([np.interp(stations,t[:,2],v) for v in t.T]) for k,t in oriented.items()}


def in_box(runs,box):
    segments=[q[s] for _,q in runs for s in contiguous(contained(q,box)) if s.stop-s.start>=2]
    return max(segments,key=lambda p:np.ptp(p[:,2])) if segments else None


def strips(root):
    w='w023'
    mesh=Surface.open(root/'geoms'/'samples'/w)
    data=json.loads((root/'eval.json').read_text())[w]
    sides={label:[list(mesh.runs(row['pixels'])) for row in data[name]]
           for label,name in [('S','straight'),('D','dynamic')]}
    height,width=data['shape']
    quartiles={f'Q{j}':list(mesh.runs(np.array([[width*j/4.-.5,y] for y in range(0,height,17)])))
               for j in (1,2,3)}
    spans={}
    for site,box in REGIONS.items():
        by_arm={key:in_box(rows[int(site[1])-1],box) for key,rows in sides.items()}
        if any(v is None for v in by_arm.values()):
            raise ValueError(f'Unmatched proposal for {site}')
        paired=common(by_arm)
        for k,runs in quartiles.items():
            alt=in_box(runs,box)
            if alt is not None and np.ptp(alt[:,2])>=192:
                paired[k]=common({k:alt})[k]
        spans[site]=paired
    return spans


def basis(horiz):
    directions=np.asarray([(t[-1]-t[0])[:2] for t in horiz])
    length=np.linalg.norm(directions,axis=1)
    valid=directions[length>1e-10]/length[length>1e-10,None]
    if len(valid)<3:
        raise ValueError('No stable XY axis')
    _,vec=np.linalg.eigh(valid.T@valid)
    x,y=vec[:,-1]
    return np.array([[x,y,0.],[-y,x,0.],[0.,0.,1.]])


def fit(train,axes):
    # Center each line independently to eliminate layer-specific intercepts.
    # Normalize by spatial variance, then pool with one vote per line.
    def moment(p):
        q=(p-p.mean(axis=0))@axes.T
        m=q.T@q
        return m/np.trace(m)
    m=np.mean([moment(x) for x in train],axis=0)
    b,c=np.linalg.solve(m[np.ix_([0,2],[0,2])]+.001*np.eye(2),m[[0,2],1])
    return axes[1]-b*axes[0]-c*axes[2]


def score(proj,test):
    q=np.stack(test)@proj
    d=q-np.median(q,axis=1,keepdims=True)
    return np.median(np.abs(d),axis=1)*PITCH


def cell(fibers,paths,extra):
    H=[t for _,f,t in fibers.values() if f=='H']
    V={i:t for i,(_,f,t) in fibers.items() if f=='V'}
    kept={i:t for i,t in V.items() if extra and i%5==0}
    held={i:t for i,t in V.items() if i not in kept}
    axes=basis(H)
    train=H+list(kept.values())
    if not held:
        raise ValueError('No held-out V runs')
    arms={}
    for key,extra_line in [('base',None),*paths.items()]:
        projection=fit(train+([] if extra_line is None else [extra_line]),axes)
        errors=score(projection,list(held.values()))
        arms[key]=dict(median_um=float(np.median(errors)),p90_um=float(np.percentile(errors,90)),
                       projection=projection.tolist(),test_values=errors.tolist())
    return dict(h=len(H),v=len(V),extra=len(kept),tested=len(held),arms=arms,ids=list(held))


def run(root):
    root=Path(root)
    spans=strips(root)
    clusters,shards=load_fibers(root)
    outputs={'files':list(shards),'runs':{}}
    for name,use_extra in [('H',False),('HV',True)]:
        records={}
        all_ids=set()
        print(name,' H V  retained | baseline, S, D [microns] | extra controls')
        for k,sub in clusters.items():
            result=cell(sub,spans[k],use_extra)
            records[k]=result
            all_ids.update(result['ids'])
            print(k,result['h'],result['v'],result['extra'],
                  *(round(v['median_um'],3) for v in result['arms'].values()),list(result['arms'])[3:])
        print('held-out IDs',len(all_ids),'of',sum(q['tested'] for q in records.values()))
        for group in ('A','B',''):
            ss=[k for k in records if k.startswith(group)]
            means=[np.mean([records[k]['arms'][a]['median_um'] for k in ss]) for a in ('base','S','D')]
            print(group or 'all',np.round(means,4),'D over S reduction %',round(100*(1-means[2]/means[1]),3))
        outputs['runs'][name]=records
    (root/'fiber-score.json').write_text(json.dumps(outputs,indent=2))
    return outputs


if __name__=='__main__':
    import sys
    run(sys.argv[1])
