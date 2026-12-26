"""Sample a curved cross-section from an uncompressed level-2 Zarr v2 CT.

The proposed collection connects its XYZ samples by straight segments.
Reslice the actual segments. Use the local parameterization only for the
transverse direction and to measure departure from the surface between
vertices. Centering is never optimized on CT intensity.
"""
from functools import lru_cache
import itertools
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import map_coordinates
from lift import Surface
import retrieve

EDGE=128
SHAPE=(9269,3808,3808)
PITCH=2.399
HALF=40
LEVEL=2
STRIDE=4
VOLUME='20251217075048'


def grid(mesh,xy,xyz,half=HALF,step=1.,refinement=None):
    """XYZ are level 0. Grid coordinates are level 2. Axis 0 is arc length."""
    xy=np.asarray(xy,dtype=float)
    xyz=np.asarray(xyz,dtype=float)
    if xy.shape!=(len(xyz),2) or xyz.shape[1:]!=(3,) or not np.isfinite(xyz).all() or len(xyz)<2:
        raise ValueError('Need a finite chain')
    ends=xyz/STRIDE
    chord=np.linalg.norm(np.diff(ends,axis=0),axis=1)
    if np.any(chord<=0) or chord.sum()>40000 or step<.5 or not 1<=half<=96:
        raise ValueError('Check arc length and units')
    arc=np.r_[0.,np.cumsum(chord)]
    target=np.linspace(0,arc[-1],1+int(np.ceil(arc[-1]/step)))
    at=lambda q:np.array([np.interp(target,arc,v) for v in q.T]).T
    center=at(ends)
    coords=at(xy)
    surface=mesh.project(coords)/STRIDE
    # Finite difference by one DS8 pixel on both sides of each E and S axis.
    u=mesh.project(coords+[1,0])-mesh.project(coords-[1,0])
    v=mesh.project(coords+[0,1])-mesh.project(coords-[0,1])
    normal=np.cross(u,v)
    scale=np.linalg.norm(normal,axis=1)[:,None]
    if not np.isfinite(scale).all() or np.any(scale<1e-8) or not np.isfinite(surface).all():
        raise ValueError('Crop at invalid surface or tangent')
    normal/=scale
    dots=(normal[1:]*normal[:-1]).sum(1)
    if np.min(dots)<=0:
        raise ValueError('Normal discontinuity inside track')
    rays=center[:,None,:]+normal[:,None,:]*np.arange(-half,half+1)[None,:,None]
    diagnostics=dict(chord_um=float(arc[-1]*STRIDE*PITCH),points=len(xy),samples=len(target),
                     half=half,pitch_um=PITCH*STRIDE,step_um=float(target[1]*PITCH*STRIDE),
                     worst_normal_change_deg=float(np.rad2deg(np.arccos(np.clip(dots.min(),-1,1)))),
                     vertex_mm=(arc*STRIDE*PITCH/1000).tolist(),
                     chord_surface_um=np.linalg.norm(center-surface,axis=1)*PITCH*STRIDE,
                     normal_um=((surface-center)*normal).sum(axis=1)*PITCH*STRIDE)
    if refinement is not None:
        # Match the identical source parameter, not the arclength of the new
        # chain. Signed normals are for display. Check full Euclidean distance.
        t=np.interp(target,arc,np.arange(len(xy)))
        xyz2=np.asarray(refinement['xyz'])/STRIDE
        projected=np.column_stack([np.interp(t,refinement['position'],v) for v in xyz2.T])
        diff=np.linalg.norm(projected-surface,axis=1)*STRIDE
        if diff.max()>refinement['refined_bound']+1e-7:
            raise ValueError('Refined profile disagrees with bound')
        diagnostics['after_um']=(diff*PITCH).round(3).tolist()
        offset=((projected-center)*normal).sum(axis=1)*PITCH*STRIDE
        diagnostics['after_normal_um']=offset.round(3).tolist()
    return rays,diagnostics


def groups(xyz):
    """Build bounded, inclusive boxes in ZYX. Never interpolate across padded chunks."""
    for start in range(0,len(xyz),48):
        part=xyz[start:start+48,:,::-1]
        lower=np.floor(part.min(axis=(0,1))).astype(int)
        upper=np.floor(part.max(axis=(0,1))).astype(int)+1
        if np.any(lower<0) or np.any(upper>=SHAPE):
            raise ValueError('Profile outside CT')
        if np.max(upper-lower)>360:
            raise ValueError('Discontinuous profile')
        yield lower,upper,part


def indices(a,b):
    return itertools.product(*(range(v//EDGE,z//EDGE+1) for v,z in zip(a,b)))


def chunk_path(cell):
    return 'checks/strip-ct/'+'-'.join(map(str,cell))


def inventory(rays):
    return {chunk_path(cell) for a,b,_ in groups(rays) for cell in indices(a,b)}


def sampler(root):
    root=Path(root)
    manifest=retrieve.manifest()
    files={**manifest['ct'],**manifest['profiles']}

    @lru_cache(maxsize=12)
    def load(cell):
        name=chunk_path(cell)
        path=retrieve.cached(root,name,files[name])
        return np.fromfile(path,dtype='u1').reshape(EDGE,EDGE,EDGE)
    return load


def take(rays,load):
    """Interpolate uint8 ZYX values at XYZ queries, including chunk boundaries."""
    pieces=[]
    for a,b,part in groups(rays):
        volume=np.empty(b+1-a,dtype=np.uint8)
        for cell in indices(a,b):
            corner=np.array(cell)*EDGE
            lo=np.maximum(a,corner)
            hi=np.minimum(b+1,corner+EDGE)
            chunk=load(cell)
            if chunk.dtype!=np.uint8 or chunk.shape!=(EDGE,EDGE,EDGE):
                raise ValueError('Expected an unsigned 8-bit CT chunk')
            target=tuple(map(slice,lo-a,hi-a))
            source=tuple(map(slice,lo-corner,hi-corner))
            volume[target]=chunk[source]
        pieces.append(map_coordinates(volume,(part-a).transpose(2,0,1),order=1,
                                      output=np.float64,mode='constant',cval=np.nan))
    result=np.concatenate(pieces,axis=0)
    if not np.isfinite(result).all():
        raise ValueError('Interpolation outside allocated region')
    return result


def selection(root,name):
    """Preset paths from the preceding study. No reference labels are required."""
    key,method=name.split('/')
    folder=root/'geoms'/'t2'/key
    mesh=Surface.open(folder)
    if key=='w013':
        import second_volume
        review=second_volume.propose(root,key)
        match=review['paths'][method+'01.1']
        return mesh,match['centers'],match['xyz']
    if key!='w023':
        raise ValueError('Unknown demonstration')
    if method=='P':
        result=json.loads((root/'published.json').read_text())
        xy=result[key]['external']['paths'][1]['pixels']
    else:
        result=json.loads((root/'eval-t2.json').read_text())
        xy=result[key][dict(S='straight',D='dynamic')[method]][0]['pixels']
    runs=list(mesh.runs(xy))
    if len(runs)!=1 or len(runs[0][1])!=len(xy):
        raise ValueError('Cannot display as a continuous track')
    return mesh,xy,runs[0][1]


NAMES=['w013/S','w013/D','w023/S','w023/D','w023/P']


def build(root):
    """Render five profiles and verify the full CT footprint."""
    import resample
    from plot_data import encode
    load=sampler(root)
    all_cells=set()
    result={}
    for key in NAMES:
        dataset=selection(root,key)
        estimate=resample.refine(*dataset)
        rays,rec=grid(*dataset,refinement=estimate)
        all_cells.update(inventory(rays))
        raster=take(rays,load)
        rec['bound_um']=estimate['refined_bound']*PITCH
        rec['new_count']=len(estimate['xyz'])
        rec['max_observed_um']=float(rec['chord_surface_um'].max())
        rec['normal_um']=rec['normal_um'].round(3).tolist()
        rec['chord_surface_um']=rec['chord_surface_um'].round(3).tolist()
        rec['image']=encode(np.floor(raster.T/8))
        rec['nonzero_pixels']=int((raster>0).sum())
        print(key,rec['samples'],round(rec['max_observed_um'],2),rec['new_count'],
              round(rec['bound_um'],2),np.percentile(raster,[0,10,50,90,100]).round(2),flush=True)
        result[key]=rec
    manifest=retrieve.manifest()
    if all_cells-set(manifest['ct'])!=set(manifest['profiles']):
        raise ValueError('Different set of profile chunks')
    return result
