"""Rigid coordinate fixtures, geometric bounds and second-volume controls."""
import unittest
import numpy as np
from lift import Surface
import extract
import profiles
import resample
import second_volume
from test_pipeline import plane


def curved():
    y,x=np.mgrid[:96,:96]
    # The bilinear field over this saddle is known in closed form.
    # Eight native voxels per edge, with a nonlinear normal component.
    return Surface([8.*x+50,8.*y+100,500+.14*x*y], [.125,.125],[768,768])


class Chords(unittest.TestCase):
    def test_saddle(self):
        m=curved()
        p=np.array([[5.,7.],[39.,44.],[62.,31.]])
        xyz=m.project(p)
        dense=resample.refine(m,p,xyz)
        self.assertGreater(dense['original_observed'],20.)
        self.assertGreater(len(dense['position']),len(p))
        self.assertLessEqual(len(dense['position']),dense['before_compaction'])
        self.assertLessEqual(dense['refined_bound'],2)
        t=np.linspace(0,2,16385)
        u,v=[np.interp(t,[0,1,2],points)+.5 for points in p.T]
        expected=np.column_stack([8*u+50,8*v+100,500+.14*u*v])
        supplied=np.stack([np.interp(t,dense['position'],points) for points in np.asarray(dense['xyz']).T],axis=1)
        error=np.linalg.norm(expected-supplied,axis=1)
        self.assertLessEqual(error.max(),dense['refined_bound']+1e-10)
        keep=np.asarray(dense['original_indices'])
        np.testing.assert_array_equal(np.array(dense['xyz'])[keep],xyz)
        np.testing.assert_array_equal(np.array(dense['position'])[keep],np.arange(3))

    def test_thin_curve(self):
        m=plane()
        t=np.array([[20,100],[21,101],[39,102],[46,102]])
        d=resample.refine(m,t,m.project(t))
        self.assertEqual(len(d['xyz']),len(t))
        self.assertLess(d['refined_bound'],1e-8)

    def test_bad_cell(self):
        m=plane()
        t=np.array([[7.,7.],[38.,38.]])
        m.axes[1][21,22]=-1
        self.assertTrue(np.all(np.isfinite(m.project(t))))
        with self.assertRaisesRegex(ValueError,'invalid mesh cell'):
            resample.refine(m,t,m.project(t))

    def test_order_and_trimming(self):
        m=curved()
        p=np.array([[52.,35.],[39.,44.],[11.,9.]])
        xyz=m.project(p)
        dense=resample.refine(m,p,xyz)
        rec=dict(xyz=xyz.tolist(),refinement=dense,evidence=dict(anchor=52))
        for start,end in ((0,2),(0,3),(1,3)):
            trim=resample.retained(rec,start,end)
            np.testing.assert_array_equal(trim[[0,-1]],xyz[[start,end-1]])
        packet=dict(schema='columnpaths-review-v1',coordinate_space='XYZ level 0',
                    volume='v',segment='s',paths={'S01.1':rec},pitch_um=7.91)
        obj=extract.select(packet,['S01.1:1:3'],1,1)['collections']['0']
        self.assertEqual(len(obj['points']),len(trim))
        np.testing.assert_array_equal(np.array([q['p'] for q in obj['points'].values()]),trim/2)
        dense['xyz'][0][0]+=2
        with self.assertRaises(ValueError):
            resample.retained(rec,0,2)

    def test_bound_and_corner(self):
        # A quadratic with loose control vector 3.8 stays below 2.0.
        ctrl=np.array([[[0.,0.,0.],[0,0,3.8],[0,0,0]],
                       [[0.,0.,0.],[0,5.,0.],[0,0,0]]])
        vals=resample.convex_bound(ctrl)
        self.assertGreaterEqual(vals[0],1.9)
        self.assertLessEqual(vals[0],2.0)
        self.assertGreaterEqual(vals[1],2.5)
        self.assertEqual(resample.partitions(np.array([[2.,2.],[0.,0.],[.5,.5]])),[[0.,.5,1.],[0.,1.]])

    def test_subdivision_invariance(self):
        # Direct 3D sampling of a non-polynomial surface at grid nodes.
        m=plane()
        x,y,z=m.axes
        z+=7*np.sin(x*.087)*np.cos(y*.122)
        rng=np.random.default_rng(42)
        for t in (rng.uniform(20,86,(5,2)) for _ in range(6)):
            r=resample.refine(m,t,m.project(t))
            i=np.linspace(0,len(t)-1,4097)
            f=np.column_stack([np.interp(i,r['position'],p) for p in np.array(r['xyz']).T])
            h=m.project(np.column_stack([np.interp(i,np.arange(len(t)),p) for p in t.T]))
            self.assertLessEqual(np.linalg.norm(h-f,axis=1).max(),r['refined_bound']+1e-8)


class Profiles(unittest.TestCase):
    def test_boundary_and_order(self):
        # Eight chunks meet at native ZYX = 128. Asymmetric linear field.
        def load(cell):
            v=[]
            for i,offset in enumerate(cell):
                size=[1,1,1];size[i]=128
                v.append((np.arange(128,dtype='f')+128*offset).reshape(*size))
            return (v[0]+2*v[1]+4*v[2]-768).clip(0,255).astype('u1')
        xyz=np.array([[[127.25,127.5,127.75],[129.,128.25,127.]],
                      [[126.25,127.4,129.5],[120.,122.,121.5]]])
        self.assertEqual(len(profiles.inventory(xyz)),8)
        np.testing.assert_allclose(profiles.take(xyz,load),xyz@[4,2,1]-768)
        with self.assertRaisesRegex(ValueError,'8-bit CT'):
            profiles.take(xyz,lambda k:load(k).astype(np.int16))
        with self.assertRaises(ValueError):
            profiles.inventory(xyz-180.)

    def test_planar_normal(self):
        m=plane()
        p=np.array([[16,22],[16,23],[16,30]],float)
        q=m.project(p)
        rays,d=profiles.grid(m,p,q)
        np.testing.assert_allclose(rays[[0,-1],profiles.HALF,:],q[[0,-1]]/4)
        np.testing.assert_allclose(d['chord_surface_um'],0,atol=1e-10)
        np.testing.assert_allclose(d['normal_um'],0,atol=1e-10)
        self.assertLessEqual(d['step_um'],9.596000001)


class Acquisitions(unittest.TestCase):
    def test_mapping(self):
        y=np.array([0.,40.5,5123.99])
        b=second_volume.centers(y,second_volume.AB)
        np.testing.assert_allclose((b+.5)*16*1.129,(y+.5)*8*2.399)
        np.testing.assert_allclose(second_volume.centers(b,1/second_volume.AB),y,atol=1e-11)

    def test_paired_coverage(self):
        im=np.full((30,70),20,dtype=np.uint8)
        im[3,20:24]=236
        im[3,51]=0
        im[4,20:25]=250
        tracks={k:np.array([[v,0],[v,12.]]) for k,v in zip('PSD',[22,37,52])}
        data=second_volume.sample_bands(tracks,im,1.,2)
        report=second_volume.summary([data])
        self.assertEqual((report['rows'],report['retained']),(13,12))
        self.assertAlmostEqual(report['outcomes']['P']['fraction'],1/12)
        self.assertEqual(report['outcomes']['S']['fraction'],0)
        im[:]=0
        empty=second_volume.summary([second_volume.sample_bands(tracks,im,1.,2)])
        self.assertEqual(empty['retained'],0)
        self.assertIsNone(empty['outcomes']['P']['fraction'])

    def test_registration_gate(self):
        rng=np.random.default_rng(2258)
        im=rng.integers(10,250,size=(1512,1512),dtype=np.uint8)
        aligned=second_volume.registration(im,im,1.)
        self.assertTrue(aligned['passed'])
        self.assertGreater(aligned['correlations']['center'],.999)
        self.assertFalse(second_volume.registration(im,np.roll(im,104,axis=1),1.)['passed'])
        self.assertFalse(second_volume.registration(im,im*0,1.)['passed'])


if __name__=='__main__':
    unittest.main()
