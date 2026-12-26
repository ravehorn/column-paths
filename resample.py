"""Bound the error of linear XYZ chords along a bilinear surface.

Check both the original and the float32 fit coordinates. CT intensity,
anatomical continuity and the behavior of another tool's decimation are
outside this bound. This never changes the proposed XY polyline.
"""
import numpy as np


LIMIT=2.


def partitions(uv):
    """Split each directed segment at every interior integer lattice crossing."""
    if not np.isfinite(uv).all() or len(uv)<2:
        raise ValueError('Expected finite mesh coordinates')
    result=[]
    for a,b in zip(uv[:-1],uv[1:]):
        stops=[0.,1.]
        for x,y in zip(a,b):
            if abs(y-x)>4096:
                raise ValueError('Excessively long segment')
            for n in range(int(np.floor(min(x,y)))+1,int(np.ceil(max(x,y)))):
                t=(n-x)/(y-x)
                if 0<t<1:
                    stops.append(float(t))
        # Integer intersections approached from two axes may be a few ulps apart.
        stops=sorted(set(stops))
        result.append(stops)
    return result


def convex_bound(control,depth=0):
    """Split a loose quadratic hull without inserting an output vertex."""
    upper=np.linalg.norm(control,axis=2).max(axis=1)
    if depth<12:
        # A compacted edge can span subdivisions no longer in the output.
        # Use de Casteljau subdivision to check its interior independently.
        use=(upper>LIMIT)&(np.linalg.norm(control[:,[0,2]],axis=2).max(axis=1)<=LIMIT)
        if use.any():
            a,b,c=control[use].transpose(1,0,2)
            left,right=.5*(a+b),.5*(b+c)
            mid=.5*(left+right)
            parts=np.stack([a,left,mid,mid,right,c],axis=1).reshape(-1,3,3)
            upper[use]=convex_bound(parts,depth+1).reshape(-1,2).max(axis=1)
    return upper


def pieces(surface,xy,xyz,step=8,tight=False):
    """Quadratic residual in the Bernstein basis on each traversed cell.

    The norm of a quadratic Bezier curve is bounded by the largest norm
    among its three control vectors. This covers the full parameter interval.
    """
    if xy.shape!=(len(xyz),2) or xyz.shape!=(len(xy),3) or not np.isfinite(xyz).all():
        raise ValueError('Malformed coordinates')
    knots=partitions((xy+.5)*step*surface.scale)
    idx=np.repeat(np.arange(len(knots)),[len(q)-1 for q in knots])
    lo=np.concatenate([q[:-1] for q in knots])
    hi=np.concatenate([q[1:] for q in knots])
    t=np.stack([lo,(lo+hi)*.5,hi],axis=1)
    def mix(v):
        return v[idx,None,:]+t[...,None]*(v[idx+1]-v[idx])[:,None,:]
    lifted=surface.project(mix(xy).reshape(-1,2),step=step).reshape(len(t),3,3)
    if not np.isfinite(lifted).all():
        raise ValueError('An edge touches an invalid mesh cell')
    residual=lifted-mix(xyz)
    controls=residual.copy()
    controls[:,1,:]=2*residual[:,1,:]-.5*(residual[:,0,:]+residual[:,2,:])
    upper=convex_bound(controls) if tight else np.linalg.norm(controls,axis=-1).max(axis=1)
    observed=np.linalg.norm(residual,axis=-1).max(axis=1)
    sag=np.linalg.norm(lifted[:,1]-.5*(lifted[:,0]+lifted[:,2]),axis=1)
    return idx,lo,hi,upper,observed,sag


def compact(surface,originals,dense_xy,dense,positions,step,tol):
    """Shortest admissible chain on the subdivision candidates for each input edge.

    Check every join against the curve, never just against removed vertices.
    Untouched input edges stay intact. For very long imports keep the safe
    subdivision to cap temporary memory. The final bound is rechecked either way.
    """
    idx,start,end,_upper,_observed,_sag=pieces(surface,dense_xy,dense,step)
    t=np.column_stack([start,(start+end)*.5,end])
    param=positions[idx,None]+t*(positions[idx+1]-positions[idx])[:,None]
    sample=dense_xy[idx,None,:]+t[...,None]*(dense_xy[idx+1]-dense_xy[idx])[:,None,:]
    controls=surface.project(sample.reshape(-1,2),step=step).reshape(-1,3,3)
    controls[:,1,:]=2*controls[:,1,:]-.5*(controls[:,0,:]+controls[:,2,:])
    edges=np.searchsorted(idx,np.arange(len(dense)))
    keep=[0]
    anchors=[0]
    for begin,finish in zip(originals[:-1],originals[1:]):
        n=finish-begin
        if n<2 or n>40 or edges[finish]-edges[begin]>72:
            keep.extend(range(begin+1,finish+1))
        else:
            group=slice(edges[begin],edges[finish])
            # All possible shortcuts within the input interval.
            i,j=np.triu_indices(n+1,2)
            a,b=i+begin,j+begin
            inside=(a[:,None]<=idx[group])&(idx[group]<b[:,None])
            slope=(dense[b]-dense[a])/(positions[b]-positions[a])[:,None]
            span=param[group][None,:,:]-positions[a,None,None]
            expected=dense[a,None,None,:]+span[...,None]*slope[:,None,None,:]
            distance=np.linalg.norm(controls[group]-expected,axis=-1).max(axis=2)
            valid=np.eye(n+1,k=1,dtype=bool)
            valid[i,j]=np.all((~inside)|(distance<tol),axis=1)
            count=np.full(n+1,n+1,dtype=int)
            parent=np.full(n+1,-1,dtype=int)
            count[0]=0
            for v in range(1,n+1):
                prev=np.flatnonzero(valid[:v,v])
                parent[v]=prev[np.argmin(count[prev])]
                count[v]=count[parent[v]]+1
            added=[]
            while n>0:
                added.append(begin+n)
                n=parent[n]
            keep.extend(reversed(added))
        anchors.append(len(keep)-1)
    return dense_xy[keep],dense[keep],positions[keep],anchors


def refine(surface,xy,xyz,step=8,*,initial_study=False):
    """Return original-anchor indices, denser XYZ and verifiable error information."""
    xy=np.asarray(xy,dtype=float)
    xyz=np.asarray(xyz,dtype=float)
    if np.any(np.linalg.norm(np.diff(xyz,axis=0),axis=1)<=0):
        raise ValueError('Zero length input edge')
    # Leave 0.01 native voxels of construction margin on every trace.
    # The acceptance test below is always 2 voxels. Reproduce the original
    # double-only study with initial_study=True, never for a new export.
    tol=LIMIT-(1e-7 if initial_study else .01)
    idx,lo,hi,base,seen,sag=pieces(surface,xy,xyz,step)
    bounds=np.zeros(len(xyz)-1)
    np.maximum.at(bounds,idx,base)
    # Within one bilinear cell, the departure of the quadratic from its
    # chord is maximal at the midpoint. For m equal parts it drops as 1/m².
    # A factor two gives the more conservative control-vector bound as well.
    splits=np.maximum(1,np.ceil(np.sqrt(2*sag/tol)).astype(int))
    marks=[[] for _ in range(len(xy)-1)]
    for i,start,stop,n in zip(idx,lo,hi,splits):
        if bounds[i]>tol:
            marks[i].extend(float(start+(stop-start)*j/n) for j in range(n))
    keep=[0]
    positions=[]
    for i,points in enumerate(marks):
        positions.append(float(i))
        for t in points:
            # Drop almost coincident additions only. The verification below
            # tests the final intervals again and will catch an unsafe merge.
            if t>1e-10 and 1-t>1e-10 and i+t-positions[-1]>1e-10:
                positions.append(i+t)
        keep.append(len(positions))
    positions.append(float(len(xy)-1))
    loc=np.asarray(positions)
    base_index=np.arange(len(xy))
    dense_xy=np.column_stack([np.interp(loc,base_index,line) for line in xy.T])
    dense=surface.project(dense_xy,step=step)
    if not np.isfinite(dense).all() or np.max(abs(dense[keep]-xyz))>1e-7:
        raise ValueError('Different mesh or original endpoints')
    dense[keep]=xyz
    before=len(dense)
    dense_xy,dense,loc,keep=compact(surface,keep,dense_xy,dense,loc,step,tol)
    lengths=np.linalg.norm(np.diff(dense,axis=0),axis=1)
    if np.any(lengths<=0) or np.any(lengths>2.5*step*np.linalg.norm(np.diff(dense_xy,axis=0),axis=1)):
        raise ValueError('Discontinuity in refined edge')
    _,_,_,after,observed,_=pieces(surface,dense_xy,dense,step,tight=True)
    if not np.isfinite(after).all() or after.max()>LIMIT:
        raise ValueError('Could not establish chord error bound')
    report=dict(limit_voxels=LIMIT,original_bound=float(base.max()),original_observed=float(seen.max()),
                refined_bound=float(after.max()),refined_observed=float(observed.max()),
                original_indices=keep,position=loc.tolist(),xyz=dense.tolist(),before_compaction=before)
    if not initial_study:
        # Multiplication by a power of two does not affect ordinary binary
        # rounding. Villa's frame conversion casts to float32 at the fit level.
        cast=dense.astype(np.float32).astype(float)
        if np.any(np.linalg.norm(np.diff(cast,axis=0),axis=1)==0):
            raise ValueError('Two distinct points coincide at fit precision')
        bound=pieces(surface,dense_xy,cast,step,tight=True)[3]
        if not np.isfinite(bound).all() or bound.max()>LIMIT:
            raise ValueError('Could not establish bound at fit precision')
        report['float32_bound']=float(bound.max())
    return report


def retained(rec,start,stop):
    """Extract a range by original vertex indices. Include all intermediate points."""
    item=rec.get('refinement')
    if not item:
        raise ValueError('Regenerate this packet with the current extractor')
    indices=np.asarray(item['original_indices'])
    old=np.asarray(rec['xyz'],float)
    full=np.asarray(item['xyz'],float)
    if (indices.shape!=(len(old),) or indices.dtype.kind not in 'iu' or
            indices[0]!=0 or indices[-1]!=len(full)-1 or np.any(indices[1:]<=indices[:-1]) or
            full.ndim!=2 or full.shape[1]!=3 or not np.array_equal(old,full[indices]) or
            not 0<=item['refined_bound']<=LIMIT or not 0<=item.get('float32_bound',np.inf)<=LIMIT):
        raise ValueError('Refinement does not match the reviewed vertices')
    return full[indices[start]:indices[stop-1]+1]
