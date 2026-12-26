"""Synthetic tests require no network, published images or outside software."""
import base64
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest
import uuid
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image
import tifffile

import extract
import lanes
from lift import Surface, contiguous
import masks
from paired import paired
from plot_data import density
import retrieve
from transfer import compare, oriented_pairs, rows_between


def printed(arc=5,noisy=False):
    """Two columns of staggered strokes on a curved, brighter-than-black substrate."""
    y,x=np.mgrid[:300,:410]
    dist=x-205-np.rint(arc*np.sin(y/36))
    image=np.full(x.shape,21,dtype=np.uint8)
    ink=(abs(dist)>11)&(abs(dist)<=130)&((x%7)<5)&((y+(dist<0)*2)%16<4)
    image[ink]=249
    if noisy:
        rng=np.random.default_rng(42)
        image[rng.random(image.shape)<.002]=191
    return image


def plane():
    y,x=np.mgrid[:300,:410]
    return Surface([(coord+10.).astype('f') for coord in [8*x,8*y,x+y]], [.125,.125], [3280,2400])


class Finding(unittest.TestCase):
    def test_curved(self):
        for noise in [False, True]:
            b=lanes.features(printed(14,noise))
            d,=lanes.paths(b)
            s,=lanes.paths(b,straight=True)
            self.assertEqual(d['anchor'],s['anchor'])
            self.assertEqual(len(set(x for x,_ in s['pixels'])),1)
            self.assertGreater(d['length'],s['length']+40)
            x,y=np.array(d['pixels']).T
            self.assertTrue(np.all(np.diff(y)==1))
            self.assertLessEqual(np.abs(np.diff(x)).max(),1)
            self.assertTrue((abs(x-205-14*np.sin(y/36))<12).all())
            self.assertGreater(min(d['peaks']),10)

    def test_density_scale_and_valley(self):
        img=np.repeat(np.repeat(printed(0),3,axis=0),3,axis=1)
        b=lanes.features(img)
        self.assertEqual(b.block,3)
        p,=lanes.paths(b)
        x=masks.reference_x(b,p['anchor'])
        self.assertEqual(x,3*205+1)
        span=masks.span(np.array(p['pixels']),3)
        self.assertEqual(len(span),p['length'])
        self.assertEqual(span[0],p['pixels'][0][1]-1)

    def test_black_tear(self):
        image=printed()
        image[140:150]=0
        d,=lanes.paths(lanes.features(image))
        rows=np.array(d['pixels'])[:,1]
        self.assertTrue(rows.max()<140 or rows.min()>=150)

    def test_abstain(self):
        a,b,c=printed(),printed(0),printed(0)
        a[:,:230]=20
        b[:,175:235]=0
        c[:]=np.max(c,axis=0)
        for im in [a,b,c,np.zeros_like(b),np.full_like(b,255),np.full_like(b,21)]:
            for method in (False,True):
                self.assertEqual(lanes.paths(lanes.features(im),method),[])

    def test_input_and_run_edges(self):
        for im in [np.zeros((400,400)),np.zeros((100,400),'u1'),np.zeros((300,300,3),'u1')]:
            with self.assertRaises(ValueError):
                lanes.features(im)
        self.assertEqual(lanes.runs([True,False,True,True]),[(0,1),(2,4)])
        self.assertEqual(lanes.runs([]),[])
        np.testing.assert_array_equal(lanes._window(np.ones((1,5)),-1,2),[[2/3,1,1,1,2/3]])


class Geometry(unittest.TestCase):
    def test_half_pixel_and_axes(self):
        m=plane()
        np.testing.assert_allclose(m.project([[32.5,18.75]]),[[274,164,62.25]])
        np.testing.assert_allclose(m.project([[32,18]],step=[8,8]),[[270,158,61]])
        self.assertTrue(np.isnan(m.project([[-.1,100],[409,4],[22,299],[np.nan,1]])).all())

    def test_poisoned_corners(self):
        for poison in (-1,np.nan,9999):
            m=plane()
            m.axes[1][12,35]=poison
            self.assertTrue(np.isnan(m.project([[34,11]])).all())
            self.assertTrue(np.isfinite(m.project([[32,11]])).all())

    def test_dont_bridge(self):
        m=plane()
        m.axes[0][120,:]=-1
        segment=np.array([[80,30],[80,40],[80,140],[80,145]],float)
        self.assertTrue(np.isfinite(m.project(segment)).all())
        self.assertEqual([s for s,_ in m.runs(segment)],[slice(0,2),slice(2,4)])
        self.assertEqual(list(m.runs([[80,30],[80,30]])),[])
        with self.assertRaises(ValueError):
            list(m.runs([[0,0],[0,1024]]))

    def test_ranges(self):
        self.assertEqual(list(contiguous([1,1,0,1,1],[0,1,1,1])),[slice(0,1),slice(1,2),slice(3,5)])
        self.assertEqual(list(contiguous([])),[])
        with self.assertRaises(ValueError):
            list(contiguous([1,1],[0,1]))

    def test_registration(self):
        m=plane()
        extract.check_registration(printed(),m)
        with self.assertRaises(ValueError):
            extract.check_registration(printed().T,m)
        with self.assertRaises(ValueError):
            Surface(m.axes,[.05,.05],m.canvas)
        with self.assertRaises(ValueError):
            Surface([m.axes[0],m.axes[2]],m.scale,m.canvas)

    def test_propose_splits(self):
        m=plane()
        m.axes[2][100,:]=-1
        r=extract.lift_tracks(extract.result(printed()),m,1.8,'volume','segment')
        self.assertEqual(list(r['paths']),['D01.1','D01.2','S01.1','S01.2'])
        self.assertEqual(r['discontinuities'][0],{'track':'D01','parts':2,'omitted':2})
        self.assertLess(r['paths']['D01.1']['centers'][-1][1],99)
        self.assertGreater(r['paths']['D01.2']['centers'][0][1],100)


class Comparison(unittest.TestCase):
    def test_mask_totals(self):
        self.assertEqual(masks.tally(np.arange(7,dtype='u1')),
                         dict(n=7,gap=1,ink=1,white=3,unknown=1,ignored=1))
        with self.assertRaises(ValueError):
            masks.tally(np.array([7]))
        mask=np.arange(6).reshape(2,3)
        self.assertEqual(masks.along(mask,np.array([.50,0]),np.array([0,1]))['ink'],1)
        with self.assertRaises(ValueError):
            masks.along(mask,np.array([2.5]),np.array([0]))

    def test_identical_rows(self):
        d=np.array([[40,.5],[40,9.5]])
        s=d+[1,0]
        p=np.array([[38,2.1],[38,8]])
        mask=np.zeros((10,100),'u1')
        mask[:,40:42]=3
        mask[6,41]=6
        mask[5:7,38]=2
        table=dict(dynamic=[dict(pixels=d)],straight=[dict(pixels=s)])
        hit,=paired(table,[dict(pixels=p)],mask)['pairs']
        self.assertEqual(list(rows_between(d,p,s)),list(range(3,9)))
        self.assertEqual(hit['D']['gap'],6)
        self.assertEqual(hit['S']['ignored'],1)
        self.assertEqual(hit['P']['white'],2)
        self.assertEqual(hit['P']['unknown'],4)
        self.assertEqual(hit['delta']['P'],{'gain':6,'loss':0})
        pairs,missing=compare([d,d+1],[p,d+[12,0]],100)
        self.assertEqual(set(pairs),{0})
        self.assertEqual(missing,[1])
        self.assertEqual(compare([d],[p+[0,6]],100),({},[0]))

    def test_turn_directions(self):
        # Rays are stored ZYX. Two sampled inward, including one with reversed levels.
        cols=dict(ray_origin_zyx=np.array([[1,0,3],[2,0,21],[3,0,21]]),
                  ray_step_zyx=np.array([[0,0,1],[0,0,-1],[0,0,-1]]),
                  crossing_offsets=np.array([0,3,5,7]),crossing_t=np.array([1,4,5,3,7,5,6]),
                  crossing_level=np.array([0,1,3,8,9,10,9]))
        axis=lambda z:np.zeros((len(z),2))
        r,start,end,n=oriented_pairs(cols,axis)
        np.testing.assert_array_equal(r,[0,1,2])
        np.testing.assert_array_equal(start,[[4,0,1],[14,0,2],[16,0,3]])
        np.testing.assert_array_equal(end,[[7,0,1],[18,0,2],[15,0,3]])
        self.assertEqual(n,2)
        with self.assertRaises(ValueError):
            oriented_pairs(dict(cols,crossing_offsets=np.array([0,1,5,7])),axis)

    def test_density_axis(self):
        im=printed()
        im[50,100]=0
        mask=np.zeros_like(im)
        mask[70,150]=3
        p=density(im,mask)
        def decode(t):
            r=p[t]
            return np.frombuffer(zlib.decompress(base64.b64decode(r['deflate'])),'u1').reshape(r['height'],r['width'])
        self.assertEqual(p['block'],1)
        self.assertEqual(decode('ink')[50,100],0)
        self.assertEqual(decode('gap')[70,150],255)
        self.assertEqual(decode('gap').sum(),255)
        with self.assertRaises(ValueError):
            density(im,mask.T)


class LocalFiles(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.image=self.home/'paper.png'
        Image.fromarray(printed()).save(self.image)
        m=plane()
        for key,a in zip('xyz',m.axes):
            tifffile.imwrite(self.home/(key+'.tif'),a)
        (self.home/'meta.json').write_text(json.dumps(dict(format='tifxyz',scale=m.scale.tolist())))
        self.axes=[dict(name=s,unit='micrometer') for s in 'zyx']
        self.metadata(m)

    def test_mask_supersedes_finite_xyz(self):
        mask=np.full((300,410),255,dtype='u1')
        mask[11,22]=0
        tifffile.imwrite(self.home/'mask.tif',mask)
        m=Surface.open(self.home)
        xyz=m.project([[20.,10.],[21.,10.],[22.,11.],[23.,11.]])
        self.assertEqual(np.isfinite(xyz).all(axis=1).tolist(),[True,False,False,True])
        self.assertIn('mask.tif',extract.geometry_hashes(self.home))
        for bad in [mask.T,mask.astype('f')]:
            tifffile.imwrite(self.home/'mask.tif',bad)
            with self.assertRaises(ValueError):
                Surface.open(self.home)

    def metadata(self,m):
        scales=[dict(path='0',coordinateTransformations=[dict(type='scale',scale=[2.5]*3)])]
        attrs=dict(multiscales=[dict(axes=self.axes,datasets=scales)],canvas_size=m.canvas.tolist(),source_group=0)
        (self.home/'.zattrs').write_text(json.dumps(attrs))

    def test_roundtrip(self):
        # The synthetic flat sheet is known analytically, including XYZ and pitch.
        f=self.home/'proposals.json'
        export=self.home/'control.json'
        with patch('sys.argv',['extract','propose',str(self.image),str(self.home),'--volume','vol1',
                               '--segment','flat','-o',str(f)]),contextlib.redirect_stdout(io.StringIO()):
            extract.main()
        payload=json.loads(f.read_text())
        self.assertEqual(payload['image_sha256'],retrieve.digest(self.image))
        self.assertEqual(len(payload['geometry_sha256']),5)
        self.assertEqual(payload['paths']['D01.1']['resize_max_um'],0)
        args=['extract','export',str(f),'--keep','D01.1:0:5','--level','2','-o',str(export)]
        with patch('sys.argv',args),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            extract.main()
        self.assertFalse(export.exists())
        with patch('sys.argv',args+['--reviewed']),contextlib.redirect_stdout(io.StringIO()):
            extract.main()
        out=json.loads(export.read_text())
        self.assertEqual(out['vc_pointcollections_json_version'],'1')
        self.assertEqual(out['coordinates'],dict(volume_uuid='vol1',scale_factor=.25))
        row=out['collections']['0']
        self.assertEqual(uuid.UUID(row['uuid']).version,5)
        comparison=extract.select(payload,['D01.1:0:5'],0,12)
        self.assertEqual(comparison['collections']['0']['uuid'],row['uuid'])
        self.assertFalse(row['winding_is_absolute'])
        self.assertEqual(row['metadata']['voxel_um'],10)
        self.assertFalse(row['metadata']['winding_is_absolute'])
        self.assertEqual(list(row['points']),list('01234'))
        for i,(x,y) in enumerate(payload['paths']['D01.1']['centers'][:5]):
            p=row['points'][str(i)]
            self.assertIsNone(p['wind_a'])
            np.testing.assert_allclose(p['p'],[(8*x+14)/4,(8*y+14)/4,(x+y+11)/4])
        with self.assertRaises(FileExistsError):
            extract.dump(export,{})
        self.assertEqual(json.loads(export.read_text()),out)

    def test_double_counting(self):
        package=extract.analyse(self.image,self.home,'s','seg')
        name='D01.1'
        for names in [[name,'S01.1'],['D01.1:0:5','D01.1:4:6'],[name+':0:1'],[name+':0:4000'],
                      [name+':-1:12'],['P01.1'],['D99.1'],[]]:
            with self.assertRaises(ValueError):
                extract.select(package,names,2,123)
        ok=extract.select(package,[name+':0:3',name+':5:7'],0,123)['collections']
        self.assertEqual(list(ok['1']['points']),['3','4'])
        self.assertNotEqual(ok['0']['uuid'],ok['1']['uuid'])
        with self.assertRaises(ValueError):
            extract.select(dict(package,pitch_um=-1),[name],0)
        package['paths'][name]['xyz'][1][0]=np.inf
        with self.assertRaises(ValueError):
            extract.select(package,[name],0)

    def test_bad_image_or_units(self):
        for img in (Image.new('RGB',(310,310)),Image.new('L',(2,32))):
            img.save(self.image)
            with self.assertRaises(ValueError):
                extract.image_pixels(self.image)
        self.axes.reverse()
        self.metadata(plane())
        with self.assertRaises(ValueError):
            extract.pitch(self.home)

    def test_already_downsampled_source(self):
        attrs=self.home/'.zattrs'
        original=json.loads(attrs.read_text())
        for group in (1,2,None):
            attrs.write_text(json.dumps(dict(original,source_group=group)))
            with self.assertRaisesRegex(ValueError,'source_group'):
                extract.analyse(self.image,self.home,'vol','new')

    def test_cache_integrity(self):
        groups=retrieve.manifest()
        for files in groups.values():
            for name,info in files.items():
                self.assertEqual(retrieve.inspect_entry(self.home,name,info),self.home/name)
        spec=['https://raw.githubusercontent.com/a/b',self.image.stat().st_size,retrieve.digest(self.image)]
        self.assertEqual(retrieve.cached(self.home,self.image.name,spec),self.image)
        with self.assertRaises(FileNotFoundError):
            retrieve.cached(self.home,'missing',spec)
        with self.assertRaises(ValueError):
            retrieve.inspect_entry(self.home,'../bad',spec)
        with self.assertRaises(ValueError):
            retrieve.inspect_entry(self.home,'bad',['http://example.org/',*spec[1:]])
        self.image.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            retrieve.cached(self.home,self.image.name,spec)


if __name__=='__main__':
    unittest.main()
