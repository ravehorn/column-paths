"""Generate a small, deliberately synthetic test for the full review workflow.

No downloads and no historical artifacts. The artificial surface is a
smooth graph over the full image and is known to have only one sheet.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile
from test_pipeline import printed


def create(folder):
    folder=Path(folder)
    folder.mkdir()
    img=printed(14,True)
    y,x=np.indices(img.shape,dtype=float)
    axes=(10+x*8,40+y*8,310+80*np.sin(y/24.)+45*np.cos(x/10.))
    for k,data in zip('xyz',axes):
        tifffile.imwrite(folder/(k+'.tif'),data.astype('f'))
    Image.fromarray(img).save(folder/'test.png')
    step=dict(path='0',coordinateTransformations=[dict(type='scale',scale=[2.5]*3)])
    names=[dict(name=k,unit='micrometer') for k in 'zyx']
    attrs=dict(canvas_size=[img.shape[1]*8,img.shape[0]*8],source_group=0,
               multiscales=[dict(axes=names,datasets=[step])])
    (folder/'meta.json').write_text(json.dumps(dict(format='tifxyz',scale=[.125,.125])))
    (folder/'.zattrs').write_text(json.dumps(attrs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    opt=parser.parse_args()
    create(opt.folder)
