"""Offline controls for spacing, coordinates and patch generation."""
from pathlib import Path
import tempfile
import unittest
import uuid
import json
import numpy as np
from PIL import Image
import tifffile
from test_pipeline import printed, plane
import extract
import fit_patch
import spacing
import resample


class Spacing(unittest.TestCase):
    def test_equal_budget(self):
        arc=np.array([0.,2.,8.,12.])
        np.testing.assert_array_equal(spacing.intervals(arc,7),np.arange(0.,13.,2.))
        with self.assertRaises(ValueError):
            spacing.intervals(arc,3)
        with self.assertRaises(ValueError):
            spacing.arc_length([[1,1],[1,1]])

    def test_bent_planar_path(self):
        m=plane()
        path=np.array([[30.,19.],[30.,22.],[34.,22.]])
        s=spacing.arc_length(path)
        v=m.project(path)
        exact=spacing.compare(m,path,s,v)
        self.assertAlmostEqual(exact['bound'],0.)
        # A chord across a 3,4,5 corner deviates by 96/7 on each XY axis.
        dropped=spacing.compare(m,path,s[[0,2]],v[[0,2]])
        self.assertAlmostEqual(dropped['observed'],np.sqrt(2.)*96./7.)
        self.assertAlmostEqual(dropped['observed'],dropped['bound'])
        with self.assertRaises(ValueError):
            spacing.compare(m,path,s[1:],v[1:])

    def test_masked_cell_inside_sparse_edge(self):
        m=plane()
        path=np.array([[9.,3.],[20.,3.]])
        xyz=m.project(path)
        m.mask=np.ones(m.axes[0].shape,dtype=bool)
        m.mask[3,14]=False
        with self.assertRaisesRegex(ValueError,'invalid mesh cell'):
            resample.refine(m,path,xyz)

    def test_coincident_float32_points(self):
        m=plane()
        xy=np.array([[3.,3.],[3.+1e-8,3.]])
        with self.assertRaisesRegex(ValueError,'fit precision'):
            resample.refine(m,xy,m.project(xy))
        with self.assertRaises(ValueError):
            fit_patch.seal(m.project(xy),2)

    def test_old_packets_cannot_be_exported_as_new(self):
        m=plane()
        xy=np.array([[16.,32.],[23.,47.]])
        xyz=m.project(xy)
        r=resample.refine(m,xy,xyz,initial_study=True)
        with self.assertRaises(ValueError):
            resample.retained(dict(xyz=xyz,refinement=r),0,2)

    def test_frame_fingerprint(self):
        a=np.array([[.125,7.,100.],[.5,8.,103.]])
        self.assertEqual(fit_patch.seal(a,2),fit_patch.seal(a/2,1))
        self.assertNotEqual(fit_patch.seal(a,2),fit_patch.seal(a,3))
        self.assertNotEqual(fit_patch.seal(a,2),fit_patch.seal(a[::-1],2))
        with self.assertRaises(ValueError):
            fit_patch.seal(a,-1)
        with self.assertRaisesRegex(ValueError,'PCL view'):
            fit_patch.adapt('',{str(uuid.uuid4()):fit_patch.seal(a,2)})

    def test_external_trace_and_provenance(self):
        points=[[80,20],[81,27],[95,21],[100,19]]
        raw=dict(coordinate_space='DS8 pixel centers',paths=[points])
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'manual.json'
            f.write_text(json.dumps(raw))
            parsed=extract.traces(f,(300,410))
            packet=extract.lift_tracks(parsed,plane(),2.5,'v','s')
            self.assertEqual(list(packet['paths']),['U01.1'])
            self.assertEqual(packet['paths']['U01.1']['centers'],points)
            packet['trace_sha256']=extract.digest(f)
            obj=extract.select(packet,['U01.1'],1,0)['collections']['0']
            self.assertEqual(obj['metadata']['kind'],'user_trace')
            self.assertEqual(obj['metadata']['trace_sha256'],packet['trace_sha256'])
            for trace in [[],[[1,2]],[[1,2],[1,2]],[[1,2],[410,3]],[[1,2],[0,np.nan]]]:
                f.write_text(json.dumps(dict(raw,paths=[trace])))
                with self.assertRaises(ValueError):
                    extract.traces(f,(300,410))
            f.write_text(json.dumps(dict(raw,coordinate_space='mesh nodes')))
            with self.assertRaises(ValueError):
                extract.traces(f,(300,410))

    def test_profile_at_corresponding_parameters(self):
        from test_geometry import curved
        import profiles
        m=curved()
        xy=np.array([[4.,7.],[71.,76.],[88.,55.]])
        xyz=m.project(xy)
        new=resample.refine(m,xy,xyz)
        _,stats=profiles.grid(m,xy,xyz,refinement=new)
        self.assertGreater(max(stats['chord_surface_um']),50.)
        self.assertLessEqual(max(stats['after_um']),4.798)
        self.assertEqual(stats['after_um'][0],0.)
        self.assertEqual(stats['after_um'][-1],0.)

    def test_only_matched_mesh(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            m=plane()
            for k,axis in zip('xyz',m.axes):
                tifffile.imwrite(root/(k+'.tif'),axis)
            (root/'meta.json').write_text(json.dumps(dict(format='tifxyz',scale=[.125,.125])))
            level=dict(path='0',coordinateTransformations=[dict(type='scale',scale=[2.5]*3)])
            axes=[dict(name=k,unit='micrometer') for k in 'zyx']
            (root/'.zattrs').write_text(json.dumps(dict(source_group=0,canvas_size=m.canvas.tolist(),
                 multiscales=[dict(axes=axes,datasets=[level])])))
            Image.fromarray(printed()).save(root/'img.png')
            d=extract.analyse(root/'img.png',root,'v','s')
            keep=['D01.1:42:93']
            token=fit_patch.verified(d,keep,root,2)
            self.assertEqual(len(token),1)
            collection=extract.select(d,keep,0,now=1)['collections']['0']
            self.assertEqual(token[collection['uuid']],fit_patch.seal([p['p'] for p in collection['points'].values()],2))
            d['paths']['D01.1']['centers'][55][0]+=1.
            with self.assertRaises(ValueError):
                fit_patch.verified(d,keep,root,2)
            (root/'meta.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'unchanged'):
                fit_patch.verified(d,keep,root,2)


if __name__=='__main__':
    unittest.main()
