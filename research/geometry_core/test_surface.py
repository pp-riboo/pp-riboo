import tempfile
import unittest
from pathlib import Path
import numpy as np
from surface import render, load_ply, all_component_bounds


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0,0,2], [8,0,2], [0,8,2]], dtype=float)
        self.k = np.array([[2,0,0],[0,2,0],[0,0,1.]])

    def draw(self, vertices=None, faces=None, **kwargs):
        return render(self.v if vertices is None else vertices,
                      np.array([[0,1,2]]) if faces is None else faces,
                      np.eye(3), np.zeros(3), self.k, size=(12,12), **kwargs)

    def test_triangle_interior_not_only_vertices(self):
        result = self.draw()
        self.assertTrue(result.mask[3,3])
        self.assertGreater(result.mask.sum(), 30)
        np.testing.assert_allclose(result.world[3,3], [3,3,2])

    def test_front_surface_wins_independent_of_order(self):
        v = np.vstack([self.v*2, self.v])
        for faces in [np.array([[0,1,2],[3,4,5]]), np.array([[3,4,5],[0,1,2]])]:
            result = self.draw(v, faces)
            self.assertEqual(result.depth[2,2], 2.)
            np.testing.assert_allclose(result.world[2,2], [2,2,2])

    def test_perspective_world_reprojects_to_pixel(self):
        result = self.draw(np.array([[0,0,1],[16,0,4],[0,12,3.]]))
        xyz = result.world[result.mask]
        uvw = xyz @ self.k.T
        yy, xx = np.where(result.mask)
        np.testing.assert_allclose(uvw[:,:2]/uvw[:,2,None], np.stack([xx,yy],axis=1), atol=1e-10)

    def test_translated_rotated_camera_with_skew_and_principal_point(self):
        angle=.7
        rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        position=np.array([4.,-3.,10.])
        camera_vertices=np.array([[0,0,1],[16,0,4],[0,12,3.]])
        vertices=camera_vertices@rotation.T+position
        intrinsic=np.array([[2.,.2,1.],[0,2.,2.],[0,0,1.]])
        result=render(vertices,np.array([[0,1,2]]),rotation,position,intrinsic,size=(14,15))
        self.assertGreater(result.mask.sum(),20)
        camera=(result.world[result.mask]-position)@rotation
        projected=camera@intrinsic.T
        yy,xx=np.where(result.mask)
        np.testing.assert_allclose(projected[:,:2]/projected[:,2,None],np.stack([xx,yy],1),atol=1e-10)
        np.testing.assert_allclose(camera[:,2],result.depth[result.mask],atol=1e-10)

    def test_near_clipping_and_behind_camera(self):
        v = np.array([[-1,-1,-1],[8,0,2],[0,8,2.]])
        result = self.draw(v, near=.1)
        self.assertTrue(result.mask.any())
        self.assertTrue((result.depth[result.mask] >= .1).all())
        uvw=result.world[result.mask]@self.k.T
        yy,xx=np.where(result.mask)
        np.testing.assert_allclose(uvw[:,:2]/uvw[:,2,None],np.stack([xx,yy],1),atol=1e-10)
        self.assertFalse(self.draw(-self.v).mask.any())

    def test_small_disconnected_target_is_not_discarded(self):
        mask = np.zeros((20,20)); mask[1:8,1:8]=1; mask[15,18]=1
        self.assertEqual(all_component_bounds(mask), (1,1,19,16))
        self.assertIsNone(all_component_bounds(np.zeros((2,2))))

    def test_color_and_face_identity(self):
        result = self.draw(colors=np.tile([255,0,0],(3,1)))
        np.testing.assert_equal(result.rgb[3,3], [255,0,0])
        self.assertEqual(result.face_ids[3,3], 0)
        self.assertEqual(result.face_ids[11,11], -1)

    def test_invalid_camera_and_mesh_fail(self):
        with self.assertRaises(ValueError): self.draw(faces=np.array([[0,1,99]]))
        with self.assertRaises(ValueError): self.draw(near=0)
        with self.assertRaises(ValueError): self.draw(np.full((3,3), np.nan))

    def test_invalid_image_dimensions_and_noncanonical_intrinsics_fail(self):
        for size in [(12.5,12),(True,False),(12,),(-1,12)]:
            with self.assertRaises(ValueError):render(self.v,np.array([[0,1,2]]),np.eye(3),np.zeros(3),self.k,size=size)
        intrinsic=self.k.copy();intrinsic[2,2]=1.000001
        with self.assertRaises(ValueError):render(self.v,np.array([[0,1,2]]),np.eye(3),np.zeros(3),intrinsic)

    def test_invalid_ply_declarations_and_indices_are_rejected(self):
        header='ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\n'
        face_property='property list uchar int vertex_indices\n'
        vertices=self.v.astype('<f4').tobytes()
        with tempfile.TemporaryDirectory(prefix='test-only-',dir=Path(__file__).parent) as folder:
            path=Path(folder)/'sample.ply'
            valid=np.array([(3,[0,1,2])],dtype=[('n','u1'),('ids','<i4',(3,))]).tobytes()
            for declaration in ['',face_property*2]:
                path.write_bytes((header+declaration+'end_header\n').encode()+vertices+valid)
                with self.assertRaises(ValueError):load_ply(path)
            invalid=np.array([(3,[0,1,-1])],dtype=[('n','u1'),('ids','<i4',(3,))]).tobytes()
            path.write_bytes((header+face_property+'end_header\n').encode()+vertices+invalid)
            with self.assertRaisesRegex(ValueError,'indices'):load_ply(path)

    def test_ply_keeps_all_vertices_and_rgb(self):
        dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
        a=np.zeros(160003,dtype=dtype)
        for i,n in enumerate(['x','y','z']): a[n][-3:]=self.v[:,i]
        a['red']=255
        face=np.array([(3,[160000,160001,160002])],dtype=[('n','u1'),('ids','<u4',(3,))])
        header='ply\nformat binary_little_endian 1.0\nelement vertex 160003\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n'
        with tempfile.TemporaryDirectory(prefix='test-only-',dir=Path(__file__).parent) as folder:
            path=Path(folder)/'sample.ply';path.write_bytes(header.encode()+a.tobytes()+face.tobytes())
            v,f,c=load_ply(path)
            self.assertEqual(len(v),160003)
            self.assertTrue(self.draw(v,f,colors=c).mask[3,3])

if __name__ == '__main__': unittest.main()
