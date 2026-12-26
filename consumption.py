"""Reproduce the CPU view check without launching a fit or storing annotations.

The four source files must be read and their contents verified before use.
The regular view is genuine pinned Villa code. Its in-memory materialized
records are fixtures. There are no patches, linked fibers or real approvals.
"""
import argparse
import ast
import copy
from pathlib import Path
import json
from types import SimpleNamespace
import uuid
import numpy as np
import fit_patch
import spacing


def definitions(scope,text,names,owner=None):
    """Load only named top-level definitions after pin checks. No module imports."""
    body=ast.parse(text).body
    if owner:
        body=next(x for x in body if isinstance(x,ast.ClassDef) and x.name==owner).body
    nodes=[x for x in body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names]
    if sorted(x.name for x in nodes)!=sorted(names):
        raise ValueError('Unexpected definitions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'Villa pinned CPU view','exec'),scope)


def methods(source,entries=None):
    ctx=dict(np=np,copy=copy)
    definitions(ctx,source['object_store_inputs.py'],['xyz_to_fit_zyx'],'ObjectFrame')
    definitions(ctx,source['spiral_helpers.py'],['_decimate_ordered_points_min_spacing'])
    view=source['pcl_views.py']
    if entries:
        view=fit_patch.adapt(view,entries)
    definitions(ctx,view,['_UnattachedPclStripList','normalise_pcl_winding_annotations',
                          'longest_run_in_z_window','regular_unattached_strip','regular_pcl_views'])
    if 'self.pcl_unattached_pcl_min_point_spacing = 16.0\n' not in source['config.py']:
        raise ValueError('Default changed')
    return SimpleNamespace(**ctx)


def record(methods,uid,xyz,fit=2):
    shape=SimpleNamespace(to_fit=1./2**fit)
    zyx=methods.xyz_to_fit_zyx(shape,xyz)
    points={j:dict(zyx=v,winding_annotation=float('nan')) for j,v in reversed(list(enumerate(zyx)))}
    return dict(points=points,sampling_group='unannotated-example',
                metadata=dict(reference={'object':uid},input_role='object_store',winding_is_absolute=False))


def run(methods,collection,low=0,high=1e7,spacing_vox=16.):
    cross,strips,groups=methods.regular_pcl_views(copy.deepcopy(collection),{},z_begin=low,
                           z_end=high,z_margin=0.,min_point_spacing=spacing_vox)
    if cross or len(strips)!=len(groups) or any(np.any(v['windings']!=0) for v in strips):
        raise ValueError('Unexpected attachments or nonzero windings')
    return {item['id']:item['zyxs'] for item in strips}


def diagnostic(row,mesh,zyx):
    xy,arc,s,dense=spacing.chain(row)
    cast=(dense/4).astype(np.float32)[:,::-1]
    # Match ordered coordinates as an exact subsequence, never by nearest neighbor.
    idx=0
    survivors=[]
    for point in zyx:
        while idx<len(cast) and not np.array_equal(cast[idx],point):
            idx+=1
        if idx==len(cast):
            raise ValueError('Unexpected coordinate in native output')
        survivors.append(idx)
        idx+=1
    val=spacing.compare(mesh,xy,s[survivors],zyx[:,::-1].astype(float)*4)
    val['anchors_kept']=len(set(row['refinement']['original_indices']).intersection(survivors))
    return val


def measure(source,root,bundle):
    base=methods(source)
    entries={}
    data={}
    for i,(name,mesh,q) in enumerate(spacing.examples(root,bundle)):
        ident=str(uuid.uuid5(uuid.NAMESPACE_URL,'https://example.org/study/'+name))
        xyz=q['refinement']['xyz']
        entries[ident]=fit_patch.seal(xyz,2)
        data[2*i]=record(base,ident,xyz)
        other=str(uuid.uuid5(uuid.NAMESPACE_URL,'https://example.org/unselected/'+name))
        data[2*i+1]=record(base,other,xyz)
    protected=methods(source,entries)
    bare=run(base,data)
    result=run(protected,data)
    unthinned=run(base,data,spacing_vox=0.)
    if len(result)!=len(data) or len(bare)!=len(data):
        raise ValueError('Lost strips')
    rows={}
    for i,(name,mesh,q) in enumerate(spacing.examples(root,bundle)):
        idx=2*i
        np.testing.assert_array_equal(result[idx+1],bare[idx+1])
        np.testing.assert_array_equal(result[idx],unthinned[idx])
        rows[name]={'default':diagnostic(q,mesh,bare[idx]),
                    'selective':diagnostic(q,mesh,result[idx])}
    spacing.describe(rows)
    for k in ('default','selective'):
        print(k,'anchors kept',sum(item[k]['anchors_kept'] for item in rows.values()))
    print('Unselected twins unchanged:',len(rows))
    return rows


def smoke(source):
    base=methods(source)
    xyz=np.column_stack([np.ones(120)*4.,np.arange(120)*4.,np.arange(120)*8.])
    uid='e1e4d261-11b2-4bdb-b743-d62c3fd44e91'
    other='85b8889c-9c34-43ee-97ff-853e9bb04018'
    selected=methods(source,{uid:fit_patch.seal(xyz,2)})
    data={77:record(base,other,xyz),9:record(base,uid,xyz)}
    complete=run(base,data,spacing_vox=0.)
    for a,b in [(0,1e7),(34,80),(180,191)]:
        clipped=run(selected,data,a,b)
        np.testing.assert_array_equal(clipped[77],run(base,data,a,b)[77])
        np.testing.assert_array_equal(clipped[9],complete[9][int(a/2):min(120,int(np.ceil(b/2)))])
        if len(clipped[77])>=len(clipped[9]):
            raise ValueError('Expected control to remain sparse')
    for fault in ('missing','moved','wrong level','link','annotation','absolute'):
        q=copy.deepcopy(data)
        p=q[9]['points'][0]
        if fault=='missing':
            del q[9]
        elif fault=='moved':
            p['zyx'][0]+=.01
        elif fault=='wrong level':
            q[9]=record(base,uid,xyz,fit=1)
        elif fault=='link':
            p['on_patch']={'id':91}
        elif fault=='annotation':
            p['winding_annotation']=0.
        elif fault=='absolute':
            q[9]['metadata']['winding_is_absolute']=True
        try:
            run(selected,q)
        except ValueError as exc:
            if not str(exc).startswith('Column Paths:'):
                raise
        else:
            raise ValueError(f'Failed to block {fault}')
    print('Three Z windows and six negative controls passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Villa spiral-fitting folder at the pinned revision')
    p.add_argument('root',type=Path)
    p.add_argument('bundle',type=Path)
    p.add_argument('--reviewed-source',action='store_true',required=True)
    p.add_argument('-o','--output',type=Path,required=True)
    args=p.parse_args()
    source=fit_patch.original(args.source)
    smoke(source)
    rows=measure(source,args.root,args.bundle)
    with args.output.open('x') as out:
        json.dump(rows,out,sort_keys=True,allow_nan=False,indent=2)
        out.write('\n')
