"""Local gap candidates for review, then explicit same-winding export.

Only pass trusted grayscale DS8 renders and matching volume geometry. No network.
The default output does not claim that any path belongs to a single turn.
"""
import argparse
import json
import math
from pathlib import Path
import re
import time
import uuid
import numpy as np
from PIL import Image
import lanes
from lift import Surface
from retrieve import digest
import resample


def dump(path,item):
    body=json.dumps(item,indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    # Never overwrite an existing annotation.
    with Path(path).open('x',encoding='utf-8') as out:
        out.write(body)


def image_pixels(path):
    # Largest test image is 157,697,100 scalar pixels. Raise the warning bound
    # only for this function. Bound memory before expanding a compressed file.
    from warnings import catch_warnings, simplefilter
    with catch_warnings():
        simplefilter('ignore',Image.DecompressionBombWarning)
        with Image.open(path) as im:
            if im.mode!='L' or im.width*im.height>160_000_000 or min(im.size)<256:
                raise ValueError('Expected single-channel 8-bit DS8, 256 px per side or more, <=160 MP')
            return np.asarray(im)


def result(image):
    band=lanes.features(image)
    return dict(shape=list(image.shape),dynamic=lanes.paths(band),straight=lanes.paths(band,straight=True))


def check_registration(image,mesh):
    if np.max(abs(mesh.canvas/8-np.asarray(image.shape)[::-1]))>1.001:
        raise ValueError('DS8 image size and surface canvas disagree. Check segment, volume, scale and T2 tag.')


def pitch(folder):
    attrs=json.loads((Path(folder)/'.zattrs').read_text())
    if attrs.get('source_group')!=0:
        raise ValueError('Direct XYZ export requires surface metadata with source_group 0')
    m=attrs['multiscales'][0]
    if [(a['name'],a.get('unit')) for a in m['axes']]!=[(v,'micrometer') for v in 'zyx']:
        raise ValueError('Expected micrometer ZYX sampling')
    level0=next(q for q in m['datasets'] if q['path']=='0')
    step=next(o['scale'] for o in level0['coordinateTransformations'] if o['type']=='scale')
    if len(step)!=3 or not 0<min(step)<=max(step)<100 or not np.isfinite(step).all() or step[1]!=step[2]:
        raise ValueError('Bad geometry pitch')
    return float(step[1])


def safe_id(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,112}',s):
        raise ValueError('Provide a short segment and volume identifier using letters, digits, dot, dash or underscore.')
    return s


def lift_tracks(data,mesh,pitch_um,volume,segment):
    """Preserve the 2D endpoints and split disjoint projected runs."""
    safe_id(volume)
    safe_id(segment)
    if not math.isfinite(pitch_um) or pitch_um<=0:
        raise ValueError('Expected positive pitch in micrometers')
    H,W=data['shape']
    scale=mesh.canvas/[W,H]
    paths={}
    rejected=[]
    for group,key in [('dynamic','D'),('straight','S'),('supplied','U')]:
        for i,rec in enumerate(data.get(group,[]),1):
            pix=np.asarray(rec['pixels'],float)
            runs=list(mesh.runs(pix))
            base=f'{key}{i:02d}'
            valid_count=0
            for part,(selected,xyz) in enumerate(runs,1):
                xy=pix[selected]
                alternative=mesh.project(xy,step=scale)
                displacement=np.linalg.norm(alternative-xyz,axis=1)*pitch_um
                valid_count+=len(xy)
                stats=(dict(anchor=i,support=None) if key=='U' else
                       {f:rec[f] for f in ('anchor','strength','support','peaks','measured_gain')})
                name=f'{base}.{part}'
                paths[name]=dict(mode=group,source_index=i-1,source_rows=[selected.start,selected.stop],
                    evidence=stats,centers=xy.tolist(),xyz=xyz.tolist(),
                    refinement=resample.refine(mesh,xy,xyz),
                    length_mm=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()*pitch_um/1000),
                    resize_max_um=float(displacement.max()) if np.isfinite(displacement).all() else None)
            if len(runs)!=1 or valid_count!=len(pix):
                rejected.append(dict(track=base,parts=len(runs),omitted=len(pix)-valid_count))
    return dict(schema='columnpaths-review-v1',volume=volume,segment=segment,pitch_um=pitch_um,
                shape=list(data['shape']),canvas=mesh.canvas.astype(int).tolist(),
                mesh_shape=list(map(int,mesh.size[::-1])),mesh_scale=mesh.scale.tolist(),
                coordinate_space='XYZ level 0',paths=paths,discontinuities=rejected)


def geometry_hashes(folder):
    folder=Path(folder)
    names=['meta.json','.zattrs','x.tif','y.tif','z.tif']
    if (folder/'mask.tif').exists():
        names.append('mask.tif')
    return {name:digest(folder/name) for name in names}


def traces(path,shape):
    """Ordered XY center coordinates. An input may turn back in x or y."""
    data=json.loads(Path(path).read_text())
    if not isinstance(data,dict) or data.get('coordinate_space')!='DS8 pixel centers':
        raise ValueError('Declare the trace coordinate convention explicitly')
    paths=data.get('paths')
    if not isinstance(paths,list) or not 1<=len(paths)<=64:
        raise ValueError('Provide a list of 1 to 64 separate traces')
    items=[]
    total=0
    for trace in paths:
        xy=np.asarray(trace,float)
        if (xy.ndim!=2 or xy.shape[1]!=2 or not 2<=len(xy)<=5000 or
                not np.isfinite(xy).all() or (xy<0).any() or (xy>=shape[::-1]).any() or
                (np.diff(xy,axis=0)==0).all(axis=1).any()):
            raise ValueError('Use distinct, in-bounds XY samples in the order of the trace')
        total+=len(xy)
        if total>25000:
            raise ValueError('Split large jobs into packets below 25,000 anchors')
        items.append(dict(pixels=xy.tolist()))
    return dict(shape=list(shape),supplied=items)


def analyse(image_path,folder,volume,segment,trace_file=None):
    image=image_pixels(image_path)
    voxel_um=pitch(folder)
    mesh=Surface.open(folder)
    check_registration(image,mesh)
    sample=result(image) if trace_file is None else traces(trace_file,image.shape)
    package=lift_tracks(sample,mesh,voxel_um,volume,segment)
    if trace_file is not None:
        package['trace_sha256']=digest(trace_file)
    from plot_data import density
    package['plot']=density(image)
    package['image_sha256']=digest(image_path)
    package['geometry_sha256']=geometry_hashes(folder)
    return package


def select(package,names,level,now=None):
    """Build collections only from explicitly selected, independently reviewed spans.

    Accepted examples: D01.1 or D02.1:15:40. Indices start at 0, end exclusive.
    """
    if package.get('schema')!='columnpaths-review-v1' or package.get('coordinate_space')!='XYZ level 0':
        raise ValueError('Unknown proposal format or coordinate order')
    volume,segment=safe_id(package['volume']),safe_id(package['segment'])
    pitch_um=float(package['pitch_um'])
    if not math.isfinite(pitch_um) or not 0<pitch_um<100:
        raise ValueError('Invalid input voxel pitch')
    if level not in (0,1,2,3) or not names:
        raise ValueError('Select at least one path and a supported output level')
    now=int(time.time()*1000) if now is None else int(now)
    cols={}
    chosen={}
    anchors={}
    index=0
    for target in names:
        q=re.fullmatch(r'([DSU]\d{2,}\.\d+)(?::(\d+):(\d+))?',target)
        if not q or q[1] not in package['paths']:
            raise ValueError(f'No such continuous path: {target}')
        name=q[1]
        rec=package['paths'][name]
        n=len(rec['xyz'])
        start,stop=(int(q[2]),int(q[3])) if q[2] is not None else (0,n)
        if not (0<=start<stop<=n and stop-start>=2):
            raise ValueError('A reviewed span needs at least two consecutive vertices')
        if any(start<b and stop>a for a,b in chosen.setdefault(name,[])):
            raise ValueError('Overlapping selections would double-count the evidence')
        chosen[name].append((start,stop))
        key=rec['evidence']['anchor']
        if anchors.setdefault(key,name[0])!=name[0]:
            raise ValueError('Choose either dynamic or straight for one seed')
        native=resample.retained(rec,start,stop)
        xyz=native/(2**level)
        if xyz.shape[1:]!=(3,) or np.any(~np.isfinite(xyz)) or np.any(xyz<0) or \
                (np.linalg.norm(np.diff(xyz,axis=0),axis=1)<=0).any():
            raise ValueError('Expected valid distinct XYZ points')
        pts={}
        for pos in xyz:
            pts[str(index)]=dict(p=pos.tolist(),wind_a=None,creation_time=now)
            index+=1
        # A collection must have a canonical identity in the object store.
        # Refer to source coordinates so exporting it at another pyramid level
        # will not create two identities for the exact same observations.
        identity=json.dumps([volume,segment,native.tolist()],allow_nan=False,separators=(',',':'))
        uid=uuid.uuid5(uuid.NAMESPACE_URL,'https://github.com/ravehorn/column-paths#v1/'+identity)
        cols[str(len(cols))]=dict(uuid=str(uid),name=f'{segment}_{name}_{start}_{stop}',
                winding_is_absolute=False,color=[.12,.70,.65],
                metadata=dict(winding_is_absolute=False,source='Column Paths',kind='intercolumnar_gap',
                              volume=volume,segment=segment,coordinate_order='XYZ',level=level,
                              voxel_um=pitch_um*(2**level),candidate=name,
                              max_mesh_error_um=resample.LIMIT*pitch_um,
                              interpolated_points=len(native)-(stop-start),
                              reviewed_range=[start,stop],image_sha256=package.get('image_sha256','')),
                points=pts)
        if name[0]=='U':
            cols[str(len(cols)-1)]['metadata'].update(kind='user_trace',trace_sha256=package['trace_sha256'])
        if 'data_credit' in package:
            cols[str(len(cols)-1)]['metadata']['data_credit']=package['data_credit']
        if 'transfer' in package:
            src=package['transfer']
            if not isinstance(src,dict) or not re.fullmatch('[0-9a-f]{64}',str(src.get('ink_sha256'))):
                raise ValueError('Bad source information for transferred path')
            cols[str(len(cols)-1)]['metadata'].update(ink_volume=safe_id(src['ink_volume']),
                                                       ink_sha256=src['ink_sha256'])
    if len({c['uuid'] for c in cols.values()})!=len(cols):
        raise ValueError('The same XYZ measurements were selected twice')
    return dict(vc_pointcollections_json_version='1',
                coordinates=dict(volume_uuid=volume,scale_factor=2.**(-level)),collections=cols)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    view=sub.add_parser('propose',help='Produce a review JSON, never automatic annotations.')
    view.add_argument('image',type=Path)
    view.add_argument('mesh',type=Path,help='Directory containing x/y/z.tif, meta.json and a matching group-0 .zattrs')
    view.add_argument('--volume',required=True,help='Exact level-0 volume identifier from the catalog metadata')
    view.add_argument('--segment',required=True)
    view.add_argument('--traces',type=Path,help='Supply a DS8 pixel-center path file instead of detecting layout gaps')
    send=sub.add_parser('export',help='Make a NEW file for inspected tracks. No upload or merge.')
    send.add_argument('proposals',type=Path)
    send.add_argument('--keep',nargs='+',required=True)
    send.add_argument('--level',choices=[0,1,2,3],type=int,required=True)
    send.add_argument('--reviewed',action='store_true',required=True,
                      help='I checked same-sheet continuity, coordinate frame and volume.')
    for action in (view,send):
        action.add_argument('-o','--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='propose':
        out=analyse(args.image,args.mesh,args.volume,args.segment,args.traces)
        print('Candidates for inspection:',', '.join(out['paths']) or 'none')
        print('Split or omitted:',out['discontinuities'])
    else:
        out=select(json.loads(args.proposals.read_text()),args.keep,args.level)
        print('Selected collections:',len(out['collections']))
    dump(args.output,out)


if __name__=='__main__':
    main()
