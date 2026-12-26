"""Fixture for a real Villa object store import and export, without scan data.

Generate fixtures in a new directory, exercise the native tools with native.sh,
then check exported objects against the analytic shape. See README.md.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from test_pipeline import printed, plane
import extract


def fixture(level):
    m=plane()
    img=printed(14,True)
    packet=extract.lift_tracks(extract.result(img),m,2.4,'inflected-plane','synthetic')
    # Two distinct, disjoint runs from a sheet with analytically known XYZ.
    # This tests point keys longer than one digit and independent collection IDs.
    # Also exercise inserted non-planar vertices on an analytic saddle.
    # Use one synthetic coordinate frame. The two sheets are disjoint.
    y,x=np.mgrid[:300,:410]
    curve=extract.Surface([m.axes[0],m.axes[1],512+x*y/16],m.scale,m.canvas)
    pts=[[v-.5,v-.5] for v in range(16,193,16)]
    features=dict(pixels=pts,anchor=1,strength=0,support=0,peaks=[],measured_gain=0)
    data=dict(dynamic=[],straight=[features],shape=img.shape)
    extra=extract.lift_tracks(data,curve,2.4,'inflected-plane','synthetic')
    packet['paths']['S02.1']=extra['paths']['S01.1']
    if len(extra['paths']['S01.1']['refinement']['xyz'])<=len(pts):
        raise ValueError('Expected extra points on the curved strip')
    return extract.select(packet,['D01.1:0:127','D01.1:146:271','S02.1'],level,now=1230000000000)


def create(folder):
    folder.mkdir()
    for level in range(4):
        path=folder/f'l{level}.json'
        data=fixture(level)
        extract.dump(path,data)
        (folder/f'l{level}.ids').write_text(''.join(i+' '+c['uuid']+'\n' for i,c in data['collections'].items()))
    print('Synthetic cases ready in',folder)


def check(folder):
    seen=set()
    total=0
    for level in range(4):
        expected=fixture(level)
        identity=[]
        for key,before in expected['collections'].items():
            report=json.loads((folder/f'export-l{level}-{key}.json').read_text())
            if report['vc_pointcollections_json_version']!='1' or list(report['collections'])!=[key]:
                raise ValueError('Changed version or identity')
            after=report['collections'][key]
            for field in ('uuid','name','winding_is_absolute','metadata'):
                if before[field]!=after[field]:
                    raise ValueError('Changed '+field)
            identity.append(after['uuid'])
            if after.get('coordinates',report.get('coordinates'))!=expected['coordinates']:
                raise ValueError('Volume or scale changed')
            ids=sorted(after['points'],key=int)
            if list(before['points'])!=ids:
                raise ValueError('Lost point identities or order')
            for pid in ids:
                p=after['points'][pid]
                if p.get('wind_a') is not None or p.get('creation_time')!=1230000000000:
                    raise ValueError('Unexpected annotation')
                np.testing.assert_array_equal(p['p'],before['points'][pid]['p'])
                # For this synthetic plane, z = (x+y)/8 + 7.5 in level-0 voxels.
                x,y,z=np.asarray(p['p'])*(2**level)
                expected_z=512+(x-10)*(y-10)/1024 if key=='2' else (x+y)/8+7.5
                np.testing.assert_allclose(z,expected_z,rtol=0,atol=1e-10)
            total+=len(ids)
        if len(set(identity))!=len(identity):
            raise ValueError('Collection identities collide')
        seen.add(tuple(identity))
    if len(seen)!=1:
        raise ValueError('Identity should be stable across pyramid levels')
    print(f'4 levels, 12 collection round trips, {total} points agree with IDs and frame')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('action',choices=['create','check'])
    args.add_argument('path',type=Path)
    q=args.parse_args()
    (create if q.action=='create' else check)(q.path)
