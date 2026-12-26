"""Small numerical plots for the offline viewer. No JPG, label PNG, CT or model files are embedded."""
from pathlib import Path
import base64
import json
import os
import sys
import zlib
import numpy as np
from PIL import Image
import extract
import lanes
from lift import Surface


def encode(a):
    a=np.asarray(a,dtype='u1')
    if a.ndim!=2:
        raise ValueError('Grid must be 2D')
    return dict(width=a.shape[1],height=a.shape[0],
                deflate=base64.b64encode(zlib.compress(a.tobytes(),9)).decode('ascii'))


def density(image,mask=None):
    """Measure ink occupancy and missing support per cell. All pitches are in DS8 pixels."""
    block=max(1,round(len(image)/300),int(np.ceil(image.shape[1]/960)))
    h,w=(x//block for x in image.shape)
    m=image[:h*block,:w*block].reshape(h,block,w,block)
    lo=(m<=6).mean(axis=(1,3))
    hi=(m>=135).mean(axis=(1,3))
    cells=np.where(lo>.5,0,np.rint(hi*254)+1)
    plot=dict(block=block,ink=encode(cells))
    if mask is not None:
        if mask.shape!=image.shape:
            raise ValueError('Gap mask size mismatch')
        area=(mask[:h*block,:w*block].reshape(h,block,w,block)==3).mean(axis=(1,3))
        plot['gap']=encode(np.rint(area*255))
    return plot


def read(f):
    return json.loads(Path(f).read_text())


def context(root,item):
    folder,code=item.split('/')
    if folder in ('samples','t2'):
        img=root/folder/(code+'.jpg')
        geom=root/'geoms'/folder/code
        naming=('20251217075048','PHerc1667-'+code+'-'+folder)
        old='eval.json' if folder=='samples' else 'eval-t2.json'
        name='PHerc. 1667 · '+code.upper()
        variant='Primary render' if folder=='samples' else 'T2 render'
        record=read(root/old)[code]
    elif folder=='transfer':
        img=root/'transfer'/'images'/'w116117.jpg'
        geom=root/'transfer'/'p4'
        naming=('20260411134726','PHercParis4-w116-117')
        name='PHerc. Paris 4 · W116–117'
        variant='Transfer'
        record=read(root/'transfer'/'paths.json')['w116117']
    elif folder in ('139','172'):
        img=root/'extension'/folder/(code+'.jpg')
        geom=root/'extension'/'meshes'/code
        naming=('20260102150214' if folder=='139' else '20261206143101',code)
        import retrieve
        source=retrieve.manifest()['extra'][str(img.relative_to(root))][0].split('/segments/')[1].split('/')[0]
        suffix=source.split('-')[1].split('_')[0].upper() if '-w' in source else source.split('-')[0]
        name='PHerc. '+folder+' · '+suffix
        variant='Additional transfer'
        record=read(root/('for'+folder+'.json'))[code]
    else:
        raise ValueError('No such sample')
    return img,geom,naming,name,variant,record


def sample(root,item):
    img,geom,naming,name,variant,record=context(root,item)
    image=extract.image_pixels(img)
    s=Surface.open(geom)
    extract.check_registration(image,s)
    data=extract.lift_tracks(record,s,extract.pitch(geom),*naming)
    data['image_sha256']=extract.digest(img)
    data['geometry_sha256']=extract.geometry_hashes(geom)
    data.update(name=name,variant=variant,example=item)
    folder,code=item.split('/')
    overlay=None
    data['other']=[]
    if folder=='t2':
        overlay=np.asarray(Image.open(root/'labels'/(code+'.png')))
        natural=read(root/'published.json')[code]
        data['scores']=natural['scores']
        data['other']=[q['pixels'] for q in natural['external']['paths']]
        data['positive_pixels']=int(read(root/'reference.json')[code]['area']['gap'])
        blocks=read(root/'paired.json').get(code)
        if blocks:
            data['pairs']=blocks['0']['pairs']
    if folder=='transfer':
        # The prior coordinates describe edge positions. Align them with our pixel centers.
        for p in read(root/'transfer'/'prior.json')['paths']:
            t=np.array([p['cols'],p['rows']]).T-.5
            ids=np.unique(np.r_[np.arange(0,len(t),8),len(t)-1])
            data['other'].append(t[ids].round(5).tolist())
    data['plot']=density(image,overlay)
    return data


def sections(root):
    """Joint XY sections through the two matched primary-render paths.

    Interpolate the common z plane, then bin into 32 gray levels for a
    quantitative CT intensity chart. Never interpolate in z across a missing chunk.
    """
    os.environ['COLUMN_PATHS_DATA']=str(root)
    sys.path.insert(0,str(Path(__file__).resolve().parent/'checks'))
    from strip_volume import bounds,paths,prepare,subvolume
    prepare()
    records={}
    numbers=read(root/'checks'/'strip-score.json')['sites']
    for site,arms in paths().items():
        out=[]
        for i,(p,q) in enumerate(zip(arms['S'],arms['D'])):
            if abs(p[2]-q[2])>1e-8:
                raise ValueError('Stations must share a height')
            lo,hi=bounds(p,q)
            lo[2]=int(np.floor(p[2]))
            hi[2]=lo[2]+1
            vox=subvolume(lo,hi).astype(float)
            t=p[2]-lo[2]
            section=np.floor(((1.-t)*vox[0]+t*vox[1])/8.)
            stats=numbers[site]['scans'][i]
            out.append(dict(origin=lo.tolist(),image=encode(section),S=p.tolist(),D=q.tolist(),
                            coherence=[stats[k]['coherence'] for k in ('S','D')]))
        records[site]=out
    return records


def dual(root,items):
    """Keep A, B and their coordinate system explicit."""
    import second_volume
    table=read(root/'second-score.json')
    joint={}
    for w in ['w023','w013','w018']:
        q=table[w]
        if not q['registration']['passed']:
            raise ValueError(f'No visual overlay permitted on {w}')
        j=next(i for i,d in enumerate(items) if d['example']=='t2/'+w)
        transferred=second_volume.propose(root,w)
        if transferred['discontinuities']:
            raise ValueError('Review the broken transfer before display')
        transferred.update(example='second/'+w,name=items[j]['name'],
                           variant='59 keV on 78 keV',other=[])
        transferred['plot']=items[j]['plot']
        transferred['compared']=q['other']
        ink=extract.image_pixels(root/'detail'/(w+'.jpg'))
        joint[w]=dict(base=j,proposal=len(items),image=density(ink),stats=q)
        items.append(transferred)
    return joint


def bundle(folder,dest):
    root=Path(folder).resolve()
    examples=['t2/w023','t2/w018','samples/w023','samples/w018','transfer/w116117']
    examples+=['t2/'+k for k in read(root/'reference.json') if k not in ('w018','w023')]
    examples+=[('139' if '0139' in k else '172')+'/'+k for k in read(root/'extra-lifts.json')]
    data=[]
    for example in examples:
        item=sample(root,example)
        data.append(item)
        print(item['name'],item['variant'],len(item['paths']),flush=True)
    ct=sections(root)
    collection=dict(items=data,ct=ct,dual=dual(root,data),profiles=read(root/'profiles.json'))
    for item in data:
        item['data_credit']={
            'license':'CC BY-NC 4.0','license_url':'https://creativecommons.org/licenses/by-nc/4.0/',
            'source':'Angelotti et al., Vesuvius Challenge – CT Scans of Herculaneum Papyri, https://scrollprize.org/data',
            'changes':'Column Paths by @ravehorn. Binned render and derived paths for research review. '
                      'Includes nerln layout maps or prior methods where identified.',
            'credits':'https://github.com/ravehorn/column-paths/blob/main/SOURCES.md'}
    package=json.dumps(collection,separators=(',',':'),allow_nan=False)
    Path(dest).write_text('window.columnExamples='+package.replace('<','\\u003c')+';\n')


if __name__=='__main__':
    bundle(sys.argv[1],sys.argv[2])
