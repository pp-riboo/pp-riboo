"""CPU tests with synthetic pixels; no public RGB/GT/network/GPU access."""
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from preprocess import canonical_rgb, decode, save_clean_png


class OrientationTest(unittest.TestCase):
    def blob(self, orientation):
        base=np.array([[1,2,3],[4,5,6]],dtype=np.uint8)
        rgb=np.repeat(base[:,:,None],3,axis=2)
        exif=Image.Exif();exif[274]=orientation
        out=io.BytesIO();Image.fromarray(rgb).save(out,format='PNG',exif=exif)
        return out.getvalue()

    def test_all_standard_codes(self):
        expected={1:[[1,2,3],[4,5,6]],2:[[3,2,1],[6,5,4]],3:[[6,5,4],[3,2,1]],
            4:[[4,5,6],[1,2,3]],5:[[1,4],[2,5],[3,6]],6:[[4,1],[5,2],[6,3]],
            7:[[6,3],[5,2],[4,1]],8:[[3,6],[2,5],[1,4]]}
        for code, values in expected.items():
            with self.subTest(code=code):
                rgb, meta=canonical_rgb(self.blob(code))
                np.testing.assert_array_equal(rgb[:,:,0],values)
                self.assertEqual(meta['exif_orientation'],code)
                self.assertEqual(meta['canonical_dimensions_wh'],[len(values[0]),len(values)])

    def test_provider_k_scaling_is_explicit(self):
        cal=dict(intrinsics_mtx=[[20,0,1],[0,21,1],[0,0,1]],dist_coeffs=[0,0,0,0,0])
        for code in [1,6,8]:
            rgb,k,meta=decode(self.blob(code),cal,long_edge=6)
            np.testing.assert_allclose(k,np.array([[40,0,2],[0,42,2],[0,0,1]]))
            self.assertEqual(list(rgb.shape[1::-1]),[6,4] if code==1 else [4,6])

    def test_derivative_drops_metadata(self):
        rgb,_=canonical_rgb(self.blob(6))
        # Keep even temporary test output inside this new experiment folder.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path=Path(tmp)/'result.png';save_clean_png(path,rgb)
            with Image.open(path) as image:self.assertEqual(dict(image.getexif()),{})

    def test_existing_rounding_is_preserved(self):
        cal=dict(intrinsics_mtx=[[20,0,1],[0,21,1],[0,0,1]],dist_coeffs=[0,0,0,0,0])
        for code,expected in [(1,[6,3]),(6,[3,6]),(8,[3,6])]:
            rgb,k,meta=decode(self.blob(code),cal,long_edge=6,previous_dimensions_wh=[6,3])
            self.assertEqual(list(rgb.shape[1::-1]),expected)


if __name__=='__main__':unittest.main()
