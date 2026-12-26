"""Lift an XY polyline to the level-0 volume in reviewable, unbroken spans.

No inference of turn number or automatic approval is performed here. Mesh
indices use center-to-node scale. Output and calculations are XYZ; a volume
stored as ZYX requires reversing the axes once, at read time.
"""
import json
from pathlib import Path
import numpy as np
import tifffile


def contiguous(ok, join=None):
    """Yield slices of valid vertices. join[i] is the edge from i to i+1."""
    ok = np.asarray(ok, dtype=bool)
    if ok.ndim != 1:
        raise ValueError('Expect a vertex mask')
    if not len(ok):
        return
    live = ok[1:] & ok[:-1]
    if join is not None:
        join = np.asarray(join, dtype=bool)
        if join.shape != live.shape:
            raise ValueError('Edge count must equal the number of vertices minus one')
        live &= join
    for i, j in zip(np.flatnonzero(ok & ~np.r_[False, live]),
                    np.flatnonzero(ok & ~np.r_[live, False])):
        yield slice(int(i), int(j)+1)


class Surface:
    def __init__(self, arrays, scale, canvas, mask=None):
        self.axes = tuple(arrays)
        self.scale = np.asarray(scale, float)
        self.canvas = np.asarray(canvas, float)
        if len(self.axes)!=3 or len({a.shape for a in self.axes})!=1 or self.axes[0].ndim!=2:
            raise ValueError('Expect three aligned 2D coordinate channels')
        if self.scale.shape!=(2,) or self.canvas.shape!=(2,) or not np.isfinite(self.scale).all() \
                or not np.isfinite(self.canvas).all() or min(self.scale)<=0 or min(self.canvas)<=0:
            raise ValueError('Bad coordinate scale or canvas')
        self.size = np.array(self.axes[0].shape[::-1])
        self.mask=None
        if mask is not None:
            mask=np.asarray(mask)
            if mask.shape!=self.axes[0].shape or mask.dtype.kind not in 'bu':
                raise ValueError('Expected an aligned binary or unsigned tifxyz mask')
            self.mask=mask>0
        if max(abs(self.size - self.canvas*self.scale))>1.01:
            raise ValueError('The canvas and physical tifxyz mesh do not match')

    @classmethod
    def open(cls, folder):
        folder=Path(folder)
        meta=json.loads((folder/'meta.json').read_text())
        attrs=json.loads((folder/'.zattrs').read_text())
        if meta['format']!='tifxyz':
            raise ValueError('Expected tifxyz metadata')
        xyz=[tifffile.memmap(folder/(c+'.tif'),mode='r') for c in 'xyz']
        # Axis order varies in older metadata. Support only isotropic grids.
        if len(meta['scale'])!=2 or meta['scale'][0]!=meta['scale'][1]:
            raise ValueError('Resolve non-isotropic mesh axes before processing')
        path=folder/'mask.tif'
        if (folder/'mask.tiff').exists():
            raise ValueError('Use one explicit aligned mask named mask.tif')
        mask=None
        if path.exists():
            with tifffile.TiffFile(path) as file:
                if len(file.series)!=1 or file.series[0].shape!=xyz[0].shape:
                    raise ValueError('The mask and tifxyz grid must be aligned')
                mask=file.asarray()
        return cls(xyz,meta['scale'],attrs['canvas_size'],mask)

    def project(self, xy, step=8.0, phase=0.5):
        """Bilinear lift. step=8 for DS8 block centers, 1 for native pixels.

        A missing corner poisons a whole sample. Invalid points remain NaN.
        For full-canvas resampling, pass step=canvas/[image_width,image_height].
        """
        xy=np.asarray(xy,float)
        if xy.ndim!=2 or xy.shape[1]!=2:
            raise ValueError('Need N by 2 XY coordinates')
        step=np.broadcast_to(np.asarray(step,float), (2,))
        if min(step)<=0 or not np.isfinite(step).all():
            raise ValueError('Invalid input pixel spacing')
        uv=(xy+phase)*step*self.scale
        valid=np.isfinite(uv).all(1)&(xy>=0).all(1)&(uv>=0).all(1)&(uv<self.size-1).all(1)
        result=np.full((len(xy),3),np.nan)
        inds=np.flatnonzero(valid)
        if not len(inds):
            return result
        uv=uv[inds]
        u,v=np.floor(uv).astype(np.int64).T
        du,dv=(uv-np.stack([u,v],axis=1)).T
        x=u[:,None]+[0,1,0,1]
        y=v[:,None]+[0,0,1,1]
        corners=np.stack([m[y,x] for m in self.axes],axis=2).astype(float)
        allowed=(np.isfinite(corners)&(corners>=0)).all(axis=(1,2))
        if self.mask is not None:
            allowed&=self.mask[y,x].all(axis=1)
        # Never connect corners separated by more than 3 nominal edge lengths.
        edges=corners[:,[1,3,2,3],:]-corners[:,[0,2,0,1],:]
        spans=np.linalg.norm(edges,axis=2)*self.scale[[0,0,1,1]]
        allowed&=(spans<=3).all(axis=1)
        weights=np.stack([(1-du)*(1-dv),du*(1-dv),(1-du)*dv,du*dv],axis=1)
        result[inds[allowed]]=np.einsum('ij,ijk->ik',weights[allowed],corners[allowed])
        return result

    def runs(self, xy, step=8.0):
        """Yield index slices and their XYZ arrays. Drop singletons and broken edges."""
        xy=np.asarray(xy,float)
        xyz=self.project(xy,step=step)
        dist=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        arc=np.linalg.norm(np.diff(xy,axis=0)*step,axis=1)
        live=(dist>0)&(dist<=arc*2.5)&(arc>0)
        # Half-mesh-cell steps check the interiors of sparse edges for missing data.
        # Avoid allocating a large temporary grid for malformed input.
        if len(arc) and np.any(arc>4096):
            raise ValueError('Densify large input gaps deliberately')
        divisions=np.maximum(1,np.ceil(np.where(live,arc,0)/min(self.scale**-1/2)).astype(int))
        for n in np.unique(divisions[divisions>1]):
            ind=np.flatnonzero((divisions==n)&live)
            t=np.linspace(0,1,int(n)+1)[None,:,None]
            trace=xy[ind,None,:]*(1-t)+xy[ind+1,None,:]*t
            sub=self.project(trace.reshape(-1,2),step=step).reshape(len(ind),-1,3)
            ds=np.linalg.norm(np.diff(sub,axis=1),axis=2)
            live[ind]&=(ds<=2.5*arc[ind,None]/n).all(axis=1)&(ds>0).all(axis=1)
        for span in contiguous(np.isfinite(xyz).all(axis=1),live):
            if span.stop-span.start>1:
                yield span,xyz[span]
