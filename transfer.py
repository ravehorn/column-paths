"""Directional comparison with older public neural crossings on PHercParis4.

All arrays are XYZ, level 2 here after explicit conversion. Each retained ray is
one local measurement of direction. It is not a winding number or a human label.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree
from lift import Surface


def read(path):
    return json.loads(Path(path).read_text())


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    d=norm(x)
    return np.divide(x,d[...,None],out=np.full_like(x,np.nan,dtype=float),where=(d>1e-10)[...,None])


def rows_between(*tracks):
    y0=max(c[0,1] for c in tracks)
    y1=min(c[-1,1] for c in tracks)
    return np.arange(np.ceil(y0), np.floor(y1)+1)


def trace(track,y):
    return np.stack((np.interp(y,track[:,1],track[:,0]),y),axis=-1)


def compare(prior,detected,width):
    # Minimum-deviation one-to-one pairing with the specified coverage filter.
    options=[]
    for i,p in enumerate(prior):
        for j,q in enumerate(detected):
            common=rows_between(p,q)
            if not len(common): continue
            n=len(rows_between(p))
            m=len(rows_between(q))
            dx=trace(q,common)[:,0]-trace(p,common)[:,0]
            mid,p90=np.percentile(abs(dx),[50,90])
            if mid>.05*width or len(common)<.5*min(n,m):
                continue
            stats=dict(index=j,overlap=len(common),prior_rows=n,our_rows=m,
                       median_px=float(mid),p90_px=float(p90),
                       signed_px=float(np.median(dx)),max_px=float(max(abs(dx))))
            options.append((mid,i,j,stats))
    used=set()
    pairs={}
    for mid,i,j,stats in sorted(options):
        if i not in pairs and j not in used:
            pairs[i]=stats
            used.add(j)
    return pairs,[i for i in range(len(detected)) if i not in used]


def axis_fn(path):
    c=read(path)['control_points']
    points=np.array(sorted((v['z'],v['x'],v['y']) for v in c),float)
    z=points[:,0]
    if np.any(np.diff(z)<=0):
        raise ValueError('Non-unique centerline z')
    def axis(q):
        if np.any(q<z[0]) or np.any(q>z[-1]):
            raise ValueError('Centerline does not cover these heights')
        return np.stack((np.interp(q,z,points[:,1]),np.interp(q,z,points[:,2])),axis=-1)
    return axis


def oriented_pairs(columns,axis):
    """Expand ZYX rays once. Only compare levels in a single ray."""
    a=columns['ray_origin_zyx'][:,::-1].astype(float)
    step=columns['ray_step_zyx'][:,::-1].astype(float)
    offsets=columns['crossing_offsets'].astype(np.int64)
    t=columns['crossing_t'].astype(float)
    level=columns['crossing_level'].astype(int)
    if offsets[0]!=0 or offsets[-1]!=len(t) or np.any(np.diff(offsets)<2):
        raise ValueError('Expected at least two crossings per retained ray')
    if len(a)!=len(offsets)-1 or len(t)!=len(level) or not np.isfinite(t).all():
        raise ValueError('Inconsistent crossing lengths')
    ray=np.repeat(np.arange(len(a)),np.diff(offsets))
    xyz=a[ray]+t[:,None]*step[ray]
    radius=norm(xyz[:,:2]-axis(xyz[:,2]))
    first,last=offsets[:-1],offsets[1:]-1
    lengths=norm(xyz[last]-xyz[first])
    if np.any(lengths<=0):
        raise ValueError('Zero length ray')
    reverse=(radius[last]-radius[first])/lengths < -.5
    i=np.flatnonzero((ray[:-1]==ray[1:])&(np.abs(np.diff(level))==1))
    r=ray[i]
    flip=reverse[r]^(level[i+1]<level[i])
    return r,xyz[i+flip],xyz[i+1-flip],int(reverse.sum())


def crossing_files(folder):
    columns={}
    for key,meta in read(folder/'manifest.json')['arrays'].items():
        if not key.replace('_','').isalnum() or meta['file']!=key+'.npy':
            raise ValueError('Malformed array filename')
        path=folder/meta['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Crossing digest mismatch')
        values=np.load(path,allow_pickle=False)
        if list(values.shape)!=meta['shape'] or values.dtype!=np.dtype(meta['dtype']):
            raise ValueError('Wrong crossing array type or shape')
        columns[key]=values
    return columns


def frame(mesh,tracks,axis):
    y=rows_between(*tracks.values())
    if not len(y):
        raise ValueError('Missing shared support')
    def at(k,xx):
        # layout-constraints reports edge coordinates; our tracks use centers.
        return mesh.project(xx,phase=0 if k=='P' else .5)/4
    xy=trace(tracks['P'],y)
    across=at('P',xy+[16,0])-at('P',xy-[16,0])
    across[:,2]=0
    centers={k:at(k,trace(q,y)) for k,q in tracks.items()}
    surf=centers['P']
    radial=unit(np.column_stack((surf[:,:2]-axis(surf[:,2]),np.zeros(len(surf)))))
    normals={'radial':radial}
    for k,q in tracks.items():
        below=at(k,trace(q,np.maximum(y-128,y[0])))
        above=at(k,trace(q,np.minimum(y+128,y[-1])))
        n=unit(np.cross(across,above-below))
        normals[k]=np.where(((n*radial).sum(1)<0)[:,None],-n,n)
    good=np.isfinite(np.stack([*centers.values(),*normals.values()])).all(axis=(0,2))
    return y,centers,normals,good


def shortlist(pairs,reference,radius=200.,skip=(8943,9055)):
    """Assign the closest admissible pair to the nearest reference sample."""
    rays,left,right,_=pairs
    tree=cKDTree(reference)
    idx=np.flatnonzero((tree.query(left)[0]<=radius)&(tree.query(right)[0]<=radius)
                        &~np.isin(rays,skip)&(norm(left-right)>1e-9))
    dist,row=tree.query((left[idx]+right[idx])*.5)
    order=np.argsort(dist,kind='stable')
    _,first=np.unique(rays[idx[order]],return_index=True)
    keep=order[first]
    return idx[keep],row[keep],len(idx)


def distribution(delta,normal):
    signed=(unit(delta)*normal).sum(1)
    return dict(n=len(delta),median_residual=float(np.median(signed)-1),
                median_um=float(np.median(signed*norm(delta))*9.6),
                reversals=int(np.sum(signed<=0)),attenuated=int(np.sum(abs(signed)<.25)))


def evaluate(pairs,info):
    rays,left,right,_=pairs
    y,centers,normals,good=info
    sel,row,candidates=shortlist(pairs,centers['P'])
    ok=good[row]
    chosen,r=sel[ok],row[ok]
    delta=right[chosen]-left[chosen]
    strict=np.ones(len(r),bool)
    for track in centers.values():
        strict&=(norm(track[r]-left[chosen])<=200)&(norm(track[r]-right[chosen])<=200)
    result=dict(rows=len(y),invalid_rows=int((~good).sum()),pairs=candidates,
                eligible=len(sel),usable=len(chosen),strict_n=int(strict.sum()))
    for name,keep in [('common',np.ones(len(r),bool)),('strict',strict)]:
        result[name]={k:distribution(delta[keep],t[r[keep]]) for k,t in normals.items()} if keep.any() else {}
    result['ray_ids']=rays[chosen].tolist()
    result['strict_ids']=rays[chosen][strict].tolist()
    return result


def run(root):
    folder=Path(root)/'transfer'
    ours=read(folder/'paths.json')['w116117']
    old=read(folder/'prior.json')
    if list(ours['shape'])!=old['image_shape']:
        raise ValueError('Image mismatch')
    p=[np.array([q['cols'],q['rows']]).T for q in old['paths']]
    m=Surface.open(folder/'p4')
    center=axis_fn(folder/'umbilicus.json')
    pairs=oriented_pairs(crossing_files(folder/'crossings'),center)
    result={'inward':pairs[3],'adjacent':len(pairs[0]),'comparison':{},'sites':{}}
    sites=[dict(P=t) for t in p]
    for k,mode in [('S','straight'),('D','dynamic')]:
        pp=[np.array(c['pixels']) for c in ours[mode]]
        matches,extra=compare(p,pp,ours['shape'][1])
        result['comparison'][k]=dict(matches=matches,extra=extra,miss=[i for i in range(len(p)) if i not in matches])
        for i,b in matches.items():
            track=pp[b['index']]
            spans=list(m.runs(track))
            if len(spans)!=1 or len(spans[0][1])!=len(track):
                raise ValueError('Transfer lift not continuous')
            sites[i][k]=track
        print(k,result['comparison'][k])
    for i,tracks in enumerate(sites):
        rec=evaluate(pairs,frame(m,tracks,center))
        result['sites'][str(i)]=rec
        print(i,{k:v for k,v in rec.items() if not k.endswith('ids')})
    (folder/'results.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    import sys
    run(sys.argv[1])
