"""Analytic and support-invariance checks for the final evaluation metric."""
import unittest
import numpy as np
from reconstruction_evaluation import chamfer_distance, prepare_chamfer_reference
from experiment_common import grade

class FixedReferenceTests(unittest.TestCase):
    def test_identical_cloud_is_zero(self):
        a=np.array([[0.,0,0],[2,0,0]])
        self.assertEqual(chamfer_distance(a,a)["chamfer"],0.)
    def test_unsquared_symmetric_distance(self):
        a=np.array([[0.,0,0]])
        b=np.array([[0.,0,0],[2,0,0]])
        self.assertEqual(chamfer_distance(a,b)["chamfer"],.5)
        self.assertEqual(chamfer_distance(b,a)["chamfer"],.5)
    def test_missing_region_is_penalized_with_same_reference(self):
        a=np.array([[0.,0,0],[2,0,0],[4,0,0]])
        ref=prepare_chamfer_reference(a)
        full=chamfer_distance(a,reference=ref)
        part=chamfer_distance(a[:1],reference=ref)
        self.assertEqual(full["n_scan_points"],part["n_scan_points"])
        self.assertGreater(part["chamfer"],full["chamfer"])
        self.assertEqual(part["completeness_mean"],2.)
    def test_empty_prediction_is_not_perfect(self):
        self.assertTrue(np.isinf(chamfer_distance([],[[0.,0,0]])["chamfer"]))
    def test_invalid_reference_rejected(self):
        with self.assertRaises(ValueError):
            prepare_chamfer_reference(np.empty((0,3)))
    def test_extent_uses_all_reference_cameras_for_partial_reconstruction(self):
        gt={i:(np.eye(3),-np.array([float(i),0,0])) for i in range(5)}
        result=grade({i:gt[i] for i in range(3)}, {}, None, gt, 5)
        self.assertEqual(result["reference_camera_extent"],4.)
        self.assertEqual(result["position_median_percent"],0.)
if __name__=="__main__":
    unittest.main()
