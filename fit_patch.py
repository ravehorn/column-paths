"""Write a narrow, opt-in patch for an isolated Villa fit. Never edit a checkout.

Only for previously inspected, fully unattached, unannotated strips in a
test fit. Do not mix this experiment into another run or resume with a
changed view. A denser view changes the samples presented to the loss.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import uuid
import numpy as np
import extract
import resample


REV='54e1f07ad8097953035351f4b1db834ee1d59c99'
PINS={
    'pcl_views.py':'14168c79df8b4e4aad047d4e8815e7ceb2532189048bfa73e34446be63f66df8',
    'spiral_helpers.py':'01b97f54b3101b81d7063d2eb48d86af8b5d9be4b83752eb3ce0a5f4be4220d4',
    'object_store_inputs.py':'c69127a22e50c7c081441d541650cba099a9eac8e9d1199605a70594ee14db1c',
    'config.py':'75149d1978fc263563c5fdcbffa44bf4f57f2284e22e0dfb693e244b3932a99c',
}


def original(folder):
    result={}
    for name,pin in PINS.items():
        raw=(Path(folder)/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(f'Expected the unmodified {name} from Villa {REV}')
        result[name]=raw.decode()
    return result


def seal(xyz,level):
    """Match the exact materialized order after conversion to fit ZYX."""
    q=np.asarray(xyz,dtype=np.float64)
    if level not in (0,1,2,3) or q.ndim!=2 or q.shape[1]!=3 or len(q)<2:
        raise ValueError('Expected native XYZ and fit level from 0 to 3')
    zyx=np.asarray(q[:,::-1]/(2**level),dtype='<f4')
    if not np.isfinite(zyx).all() or (zyx<0).any() or (np.diff(zyx,axis=0)==0).all(axis=1).any():
        raise ValueError('Invalid native path at fit precision')
    return hashlib.sha256(zyx.tobytes()).hexdigest()


def verified(packet,keep,folder,level):
    """Rebuild selected ranges from the original mesh, excluding borrowed bounds."""
    if extract.geometry_hashes(folder)!=packet.get('geometry_sha256'):
        raise ValueError('Use the original, unchanged geometry, including any mask')
    mesh=extract.Surface.open(folder)
    if extract.pitch(folder)!=packet.get('pitch_um'):
        raise ValueError('Pitch mismatch')
    selected=extract.select(packet,keep,0,now=0)
    entries={}
    validated={}
    for collection in selected['collections'].values():
        meta=collection['metadata']
        name=meta['candidate']
        a,b=meta['reviewed_range']
        source=packet['paths'][name]
        if name not in validated:
            verified=resample.refine(mesh,source['centers'],source['xyz'])
            validated[name]=dict(refinement=verified,xyz=source['xyz'])
        fresh=resample.retained(validated[name],a,b)
        chosen=np.array([v['p'] for v in collection['points'].values()])
        if not np.array_equal(chosen,fresh):
            raise ValueError('Export points do not agree with the verified mesh lift')
        entries[collection['uuid']]=seal(chosen,level)
    return entries


def adapt(text,entries):
    """Only override the spacing for a complete match, before native Z clipping."""
    if not entries:
        raise ValueError('No selected collections')
    safe={}
    for uid,digest in sorted(entries.items()):
        if str(uuid.UUID(uid))!=uid or not isinstance(digest,str) or len(bytes.fromhex(digest))!=32:
            raise ValueError('Expected collection UUID and geometry digest')
        safe[str(uuid.UUID(uid))]=bytes.fromhex(digest).hex()
    start='    cross_patch = {}\n    unattached = {}\n    for pid, pcl in point_collections.items():\n'
    end='        strip = regular_unattached_strip(pcl_id, pcl, min_point_spacing)'
    if text.count(start)!=1 or text.count(end)!=1:
        raise ValueError('Unexpected PCL view source')
    protection='''    # Column Paths. Specific unannotated collections, only in this test fit.
    # Do this before Villa's native Z-window crop. Never force a different ROI.
    import hashlib
    expected_paths = ENTRY_TABLE
    intact = set()
    for key, record in point_collections.items():
        meta = record.get('metadata') or {}
        uid = (meta.get('reference') or {}).get('object')
        if uid not in expected_paths:
            continue
        ordered = [point for _, point in sorted(
            record['points'].items(), key=lambda item: int(item[0]))]
        if (meta.get('winding_is_absolute') or meta.get('input_role') != 'object_store'
                or any('on_patch' in p or p.get('attachments')
                       or not np.isnan(p['winding_annotation']) for p in ordered)):
            raise ValueError(f'Column Paths: {uid} is attached or annotated')
        arr = np.asarray([p['zyx'] for p in ordered], dtype='<f4')
        if (arr.ndim != 2 or arr.shape[1] != 3 or
                hashlib.sha256(arr.tobytes()).hexdigest() != expected_paths.pop(uid)):
            raise ValueError(f'Column Paths: changed collection or wrong fit level for {uid}')
        intact.add(key)
    if expected_paths:
        raise ValueError(f'Column Paths: missing reviewed collections {list(expected_paths)}')
'''
    replacement='        spacing = 0.0 if pcl_id in intact else min_point_spacing\n' \
                '        strip = regular_unattached_strip(pcl_id, pcl, spacing)'
    table='{\n'+''.join(f'        {k!r}: {v!r},\n' for k,v in safe.items())+'    }'
    return text.replace(start,protection.replace('ENTRY_TABLE',table)+start).replace(end,replacement)


def patch(text,entries):
    target='spiral-fitting/pcl_views.py'
    return ''.join(difflib.unified_diff(text.splitlines(True),adapt(text,entries).splitlines(True),
                                       'a/'+target,'b/'+target))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Pinned Villa spiral-fitting directory')
    p.add_argument('review',type=Path,help='Unmodified candidate JSON, same as for export')
    p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--keep',nargs='+',required=True)
    p.add_argument('--fit-level',type=int,choices=[0,1,2,3],required=True)
    p.add_argument('--reviewed',action='store_true',required=True,
                   help='I confirmed the sheet, frame, selected intervals and fit inputs.')
    p.add_argument('-o','--output',type=Path,required=True)
    args=p.parse_args()
    base=original(args.source)['pcl_views.py']
    entries=verified(json.loads(args.review.read_text()),args.keep,args.mesh,args.fit_level)
    body=patch(base,entries)
    with args.output.open('x') as out:
        out.write(body)
    print('Local patch only. Collections:',len(entries),'fit level:',args.fit_level)
    print('Inspect the diff before using it in a separate test checkout.')
