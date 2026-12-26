"""Cross-acquisition check of frozen image evidence. No 3D export in this file."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import tifffile

import extract
import masks
import retrieve
from transfer import rows_between, trace, compare


def read(p):
    return json.loads(p.read_text())


AB=2.399/(2*1.129)
PIXEL_MM=16*1.129/1000


def centers(x,factor):
    return (np.asarray(x)+.5)*factor-.5


def check_grid(root,key,first,second):
    a=root/'geoms'/'t2'/key
    b=root/'newmeta'/key
    factors=[]
    for base,raster,group,pitch in ((a,first,0,2.399),(b,second,1,1.129)):
        info=read(base/'.zattrs')
        mesh=read(base/'meta.json')
        if info['source_group']!=group or mesh['format']!='tifxyz':
            raise ValueError(f'Unexpected surface metadata on {key}')
        if np.max(abs(np.array(info['canvas_size'])/8-raster.shape[::-1]))>1.001:
            raise ValueError(f'Canvas size on {key}')
        scale=np.asarray(mesh['scale'])
        factors.append(scale)
        if base==a:
            with tifffile.TiffFile(a/'x.tif') as f:
                shape=f.pages[0].shape
        if np.max(abs(np.array(info['canvas_size'])*2**group*scale-shape[::-1]))>1.01:
            raise ValueError(f'Different lattice on {key}')
    ratio=factors[0]/(2*factors[1])
    if not np.allclose(ratio,AB,rtol=1e-6,atol=0):
        raise ValueError(f'Inconsistent physical pitch on {key}')
    if key in ['w018','w023']:
        for axis in 'xyz':
            name=axis+'.tif'
            with tifffile.TiffFile(b/name) as f:
                if f.pages[0].shape!=shape:
                    raise ValueError(f'Mesh topology on {key}')
    return float(ratio[0])


def pooled(im):
    h,w=(a//8 for a in im.shape)
    m=im[:h*8,:w*8].reshape(h,8,w,8)
    return ((m>=135).mean(axis=(1,3)),(m>6).mean(axis=(1,3)))


def registration(first,second,factor):
    f,fs=pooled(first)
    g,gs=pooled(second)
    grid=centers(np.mgrid[0:f.shape[0]:3,0:f.shape[1]:3],factor)
    q=f[::3,::3].ravel()
    mask=fs[::3,::3].ravel()>=.9
    checks={}
    for name,offset in [('center',[0,0]),('left',[0,-13]),('right',[0,13]),
                        ('up',[-13,0]),('down',[13,0])]:
        ij=grid+np.array(offset)[:,None,None]
        mask&=map_coordinates(gs,ij,order=1,mode='constant',cval=0).ravel()>=.9
        checks[name]=map_coordinates(g,ij,order=1,mode='constant',cval=0).ravel()
    n=int(mask.sum())
    r={}
    for name,vals in checks.items():
        valid=n>1 and np.std(vals[mask])>0 and np.std(q[mask])>0
        r[name]=float(np.corrcoef(q[mask],vals[mask])[0,1]) if valid else None
    diff=None if None in r.values() else r['center']-max(v for k,v in r.items() if k!='center')
    passed=n>=2000 and diff is not None and r['center']>.20 and diff>=.05
    return dict(n=n,correlations=r,margin=diff,passed=bool(passed))


def sample_bands(arms,image,ratio,radius):
    tracks=list(arms.values())
    rows=rows_between(*tracks)
    candidates={k:centers(trace(t,rows),ratio) for k,t in arms.items()}
    y=np.floor(centers(rows,ratio)+.5).astype(int)
    x={k:np.floor(t[:,0]+.5).astype(int) for k,t in candidates.items()}
    ok=(y>=0)&(y<len(image))
    for pos in x.values():
        ok&=(pos>=radius)&(pos+radius<image.shape[1])
    active={}
    filled={}
    indices=np.arange(-radius,radius+1)
    valid=np.ones(int(ok.sum()),dtype=bool)
    for k,pos in x.items():
        values=image[y[ok,None],pos[ok,None]+indices]
        active[k]=(values>=135).sum(axis=1)
        filled[k]=(values>6).sum(axis=1)
        valid&=filled[k]>=.90*len(indices)
    return dict(n=len(rows),bounds=int(ok.sum()),active=active,filled=filled,valid=valid)


def summary(blocks):
    n=sum(b['n'] for b in blocks)
    bounds=sum(b['bounds'] for b in blocks)
    valid=np.concatenate([b['valid'] for b in blocks])
    vals={}
    for key in blocks[0]['active']:
        bright=np.concatenate([b['active'][key] for b in blocks])
        fg=np.concatenate([b['filled'][key] for b in blocks])
        vals[key]=dict(raw_count=float(bright.mean()) if bounds else None,
                       fraction=float((bright[valid]/fg[valid]).mean()) if valid.any() else None)
    return dict(rows=n,in_bounds=bounds,retained=int(valid.sum()),outcomes=vals)


def endpoint(data,prior,matched,image,ratio,registered):
    subsets={}
    for width in (.25,.5,1.):
        radius=round(width/PIXEL_MM)
        sites=[]
        for triplet in matched['0']['pairs']:
            i,j,k=triplet['pair']
            arms=dict(P=prior['external']['paths'][j],S=data['straight'][k],D=data['dynamic'][i])
            records={label:np.array(row['pixels'],float) for label,row in arms.items()}
            bands=sample_bands(records,image,ratio,radius)
            if bands['n']!=triplet['D']['n']:
                raise ValueError('Different common rows')
            sites.append(bands)
        subsets[str(width)]=dict(radius=radius,total=summary(sites),sites=[summary([q]) for q in sites])
    def better(row,key,strict):
        d,base=[row['outcomes'][a]['fraction'] for a in ('D',key)]
        if d is None or base is None or not base>0:
            return False
        return d<=.8*base and base-d>=.01 if strict else d<base
    main=subsets['0.5']
    hits={k:bool(registered and better(main['total'],k,True)
            and sum(q['retained']>=200 and better(q,k,False) for q in main['sites'])>=2
            and all(better(subsets[a]['total'],k,False) for a in ['0.25','1.0'])) for k in ('P','S')}
    return dict(radii=subsets,threshold=hits)


def transfer(data,mask,new,ratio):
    out={}
    for group in ('dynamic','straight'):
        a=[np.asarray(q['pixels']) for q in data[group]]
        b=[centers(q['pixels'],1/ratio) for q in new[group]]
        pairs,unmatched=compare(a,b,mask.shape[1])
        values=[]
        for q in b:
            y=rows_between(q).astype(int)
            x=np.interp(y,q[:,1],q[:,0])
            ok=(y>=0)&(y<mask.shape[0])&(x>=-.5)&(x<mask.shape[1]-.5)
            v=masks.along(mask,x[ok],y[ok])
            v['outside']=int((~ok).sum())
            values.append(v)
        out[group]=dict(source_count=len(a),observed_count=len(b),matches=pairs,
                        extra=unmatched,mask_samples=values)
    return out


def propose(root,key):
    """Run on a second, co-indexed T2 acquisition and lift on the first.

    This is limited to the exact known pairs with frozen correspondence.
    No B volume XYZ or B physical scale metadata enters the A output.
    """
    root=Path(root)
    m=retrieve.manifest()
    files={k:v for group in ('demo','paths','compare','second') for k,v in m[group].items()}
    if key not in [Path(k).stem for k in m['second'] if k.startswith('detail/')]:
        raise ValueError('Choose a known pair from the manifest')
    primary=root/'geoms'/'t2'/key
    before=root/'t2'/(key+'.jpg')
    other=root/'detail'/(key+'.jpg')
    names=['meta.json','.zattrs','x.tif','y.tif','z.tif']
    required=[before,other]+[primary/k for k in names]
    required+=[root/'newmeta'/key/k for k in (names if key in ['w018','w023'] else names[:2])]
    for path in required:
        rel=path.relative_to(root).as_posix()
        retrieve.cached(root,rel,files[rel])
    a,b=extract.image_pixels(before),extract.image_pixels(other)
    ratio=check_grid(root,key,a,b)
    reg=registration(a,b,ratio)
    if not reg['passed']:
        raise ValueError('Failed registration control, no transfer')
    result=extract.result(b)
    result['shape']=list(a.shape)
    for arm in ('dynamic','straight'):
        for track in result[arm]:
            track['anchor']=float(centers(track['anchor'],1/ratio))
            track['pixels']=centers(track['pixels'],1/ratio).tolist()
    m=extract.Surface.open(primary)
    extract.check_registration(a,m)
    packet=extract.lift_tracks(result,m,extract.pitch(primary),'20251217075048',
                               'PHerc1667-'+key+'-t2-from-59keV')
    from plot_data import density
    packet['plot']=density(a)
    packet['image_sha256']=retrieve.digest(before)
    packet['geometry_sha256']=extract.geometry_hashes(primary)
    packet['transfer']=dict(ink_volume='20260323082859',ink_sha256=retrieve.digest(other),
                            input_group=1,grid_ratio=ratio,registration=reg)
    return packet


def evaluate(root):
    root=Path(root)
    manifest=retrieve.manifest()
    data=read(root/'eval-t2.json')
    prior=read(root/'published.json')
    matched=read(root/'paired.json')
    keys=sorted(Path(path).stem for path in manifest['second'] if path.startswith('detail/'))
    if len(keys)!=14 or set(keys)!=set(prior):
        raise ValueError('Different set of T2 cases')
    result={}
    for w in keys:
        first=extract.image_pixels(root/'t2'/(w+'.jpg'))
        other=extract.image_pixels(root/'detail'/(w+'.jpg'))
        ratio=check_grid(root,w,first,other)
        check=registration(first,other,ratio)
        del first
        rec=dict(ratio=ratio,registration=check)
        if w in matched:
            rec['test']=endpoint(data[w],prior[w],matched[w],other,ratio,check['passed'])
        found=extract.result(other)
        mask=np.asarray(Image.open(root/'labels'/(w+'.png')))
        rec['other']=transfer(data[w],mask,found,ratio)
        print(w,check['n'],check['passed'],check['correlations']['center'],
              [rec['other'][g]['observed_count'] for g in ('dynamic','straight')],flush=True)
        result[w]=rec
        del other,mask,found
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--propose',required=True,help='A T2 segment, e.g. w013')
    parser.add_argument('-o','--output',type=Path,required=True)
    opt=parser.parse_args()
    packet=propose(opt.root,opt.propose)
    extract.dump(opt.output,packet)
    print('Candidates for inspection:',', '.join(packet['paths']) or 'none')
