"""Reproduce the observed 2D and 3D results in a dedicated local *data* directory.

Each suite verifies input files before running. Never downloads data itself.
Use retrieve.py first. Running a suite replaces its generated summaries.
"""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import extract
import retrieve

HERE=Path(__file__).resolve().parent
SUITES={
    'pilot':['demo','paths','compare','geometry'],
    'published':['demo','paths','compare','baseline'],
    'second':['demo','paths','compare','baseline','second'],
    'profiles':['demo','paths','compare','baseline','second','ct','profiles'],
    'fiber':['demo','paths','geometry','fibers'],
    'paris':['paris'],
    'extra':['extra'],
    'guards':['demo','paths','geometry','fibers','turns','ct'],
}


def save(p,data):
    if p.is_symlink() or p.is_dir():
        raise ValueError(f'Unsafe output {p}')
    p.write_text(json.dumps(data,indent=2,allow_nan=False))


def batch(root,folder,out):
    d={}
    expected=sorted(k for group in retrieve.manifest().values() for k in group
                    if str(Path(k).parent)==folder and k.endswith('.jpg'))
    if not expected:
        raise ValueError('No matching images in the manifest')
    for key in expected:
        path=root/key
        item=extract.result(extract.image_pixels(path))
        d[path.stem]=item
        print(key,*(len(item[a]) for a in ('dynamic','straight')),flush=True)
    save(root/out,d)
    return d


def lift(root,folder,image,geo):
    name=image.stem
    packet=extract.analyse(image,geo,'test',name)
    rec={'image':image.name,'pitch_um':packet['pitch_um'],'paths':[
        dict(id=k,vertices=len(q['xyz']),length_mm=q['length_mm'],resize_max_um=q['resize_max_um'])
        for k,q in packet['paths'].items()],'discontinuities':packet['discontinuities']}
    return rec


def checks(root):
    # Reproduction scripts insist on the original raw data and local hashes.
    env={**os.environ,'COLUMN_PATHS_DATA':str(root)}
    modules=['turn_data','turn_pairs','turn_score','turn_ct','turn_support',
             'strip_score','strip_sensitivity','test_checks']
    for name in modules:
        subprocess.run([sys.executable,'-B',str(HERE/'checks'/(name+'.py'))],env=env,check=True)


def run(root,suites):
    root=Path(root).resolve()
    suites=set(suites)
    if 'profiles' in suites:
        suites.add('second')
    if 'second' in suites:
        suites.add('published')
    if not root.is_dir() or root==HERE:
        raise ValueError('Use a dedicated research cache separate from the code.')
    sources=retrieve.manifest()
    for key in sorted({k for s in suites for k in SUITES[s]}):
        for name,ref in sources[key].items():
            retrieve.cached(root,name,ref)
    if {'pilot','fiber','published','guards'}.intersection(suites):
        batch(root,'samples','eval.json')
    if 'pilot' in suites or 'published' in suites:
        import masks
        t2=batch(root,'t2','eval-t2.json')
        result=masks.evaluate(root,t2)
        save(root/'reference.json',result)
        print('T2 masks',len(result))
    if 'pilot' in suites:
        result={}
        for folder in ('samples','t2'):
            for w in ('w018','w023'):
                result[folder+'/'+w]=lift(root,folder,root/folder/(w+'.jpg'),root/'geoms'/folder/w)
        save(root/'lifts.json',result)
    if 'published' in suites:
        import published,paired
        published.run(root,root/'baseline'/'projection.py')
        paired.run(root)
    if 'second' in suites:
        import second_volume
        save(root/'second-score.json',second_volume.evaluate(root))
    if 'profiles' in suites:
        import profiles
        save(root/'profiles.json',profiles.build(root))
    if 'fiber' in suites or 'guards' in suites:
        import fibers
        fibers.run(root)
    if 'guards' in suites:
        checks(root)
    if 'paris' in suites:
        import transfer
        batch(root,'transfer/images','transfer/paths.json')
        transfer.run(root)
    if 'extra' in suites:
        stats={}
        for name in ('139','172'):
            folder='extension/'+name
            recs=batch(root,folder,'for'+name+'.json')
            for k,rec in recs.items():
                if rec['dynamic'] or rec['straight']:
                    stats[k]=lift(root,folder,root/folder/(k+'.jpg'),root/'extension'/'meshes'/k)
        save(root/'extra-lifts.json',stats)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('root',type=Path)
    args.add_argument('suites',nargs='+',choices=sorted(SUITES))
    args.add_argument('--reviewed-source',action='store_true',
                      help='I reviewed the pinned external baseline source used by the published suite.')
    p=args.parse_args()
    if {'published','second','profiles'}.intersection(p.suites) and not p.reviewed_source:
        args.error('Review the pinned comparison source, then add --reviewed-source.')
    run(p.root,p.suites)
