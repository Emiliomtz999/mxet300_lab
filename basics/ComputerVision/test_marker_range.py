"""Numerical geometry and failure tests; no physical camera or motors used."""
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from calibrate_camera import board_points, fit_calibration, find_board
from vision_core import Tracker, load_config
from vision_io import atomic_json, boot_id, read_range
from vision_range import (estimate_range, load_calibration, marker_points,
                          scaled_matrix, validate_calibration)

ROOT = Path(__file__).resolve().parents[1]


def calibration():
    return {"schema_version": 1, "model": "opencv_pinhole", "image_size": [640, 480],
            "camera_matrix": [[600., 0., 320.], [0., 610., 240.], [0., 0., 1.]],
            "dist_coeffs": [-.12, .04, .001, -.002, 0.], "capture_source": "0"}


def projection(data, translation=(.04, -.02, .55), rotation=(math.pi-.25, .1, .03), length=.06):
    return cv2.projectPoints(marker_points(length), np.array(rotation), np.array(translation),
                             np.array(data['camera_matrix']), np.array(data['dist_coeffs']))[0].reshape(4, 2)


class RangeTests(unittest.TestCase):
    def test_known_metric_range_depth_and_distortion(self):
        data = calibration()
        for tv in [(0., 0., .35), (.10, -.04, .60), (-.04, .03, 1.1)]:
            result = estimate_range(projection(data, tv), .06, data, (640, 480))
            self.assertTrue(result['valid'], result)
            self.assertAlmostEqual(result['range_m'], np.linalg.norm(tv), places=5)
            self.assertAlmostEqual(result['depth_m'], tv[2], places=5)
            np.testing.assert_allclose(result['position_m'], tv, atol=1e-5)

    def test_frontal_square(self):
        data = calibration()
        result = estimate_range(projection(data, (0., 0., .4), (math.pi, 0., 0.)), .06, data, (640, 480))
        self.assertTrue(result['valid'], result)
        self.assertAlmostEqual(result['range_m'], .4, places=5)

    def test_processing_resize_preserves_range(self):
        data = calibration()
        points = projection(data)
        full = estimate_range(points, .06, data, (640, 480), (640, 480))
        half = estimate_range(points/2, .06, data, (320, 240), (640, 480))
        self.assertTrue(half['valid'], half)
        self.assertAlmostEqual(full['range_m'], half['range_m'], places=6)
        np.testing.assert_allclose(scaled_matrix(data, (320, 240))[0], [300, 0, 160])

    def test_wrong_native_resolution_and_crop_disable_range(self):
        data = calibration()
        result = estimate_range(projection(data)/2, .06, data, (320, 240), (1280, 960))
        self.assertFalse(result['valid'])
        self.assertIn('resolution', result['reason'])
        with self.assertRaises(ValueError):
            scaled_matrix(data, (320, 180))

    def test_missing_calibration_size_tiny_clipped_and_bad_corners(self):
        data = calibration()
        points = projection(data)
        self.assertFalse(estimate_range(points, .06, None, (640,480))['valid'])
        for size in [None, 0, -1, float('nan'), True]:
            self.assertFalse(estimate_range(points,size,data,(640,480))['valid'])
        self.assertFalse(estimate_range(points,.06,data,(640,480),clipped=True)['valid'])
        self.assertFalse(estimate_range(projection(data,(0.,0.,5.)),.06,data,(640,480))['valid'])
        for invalid in [np.zeros((4,2)), np.full((4,2),np.nan), points[[0,2,1,3]]]:
            self.assertFalse(estimate_range(invalid,.06,data,(640,480))['valid'])

    def test_bad_pose_fit_does_not_report_distance(self):
        data=calibration()
        points=projection(data)
        points[0]+=[24,-18]
        result=estimate_range(points,.06,data,(640,480))
        self.assertFalse(result['valid'], result)
        self.assertIsNone(result['range_m'])

    def test_marker_length_directly_sets_metric_scale(self):
        data=calibration()
        points=projection(data)
        one=estimate_range(points,.06,data,(640,480))
        two=estimate_range(points,.12,data,(640,480))
        self.assertAlmostEqual(two['range_m']/one['range_m'],2,places=5)

    def test_calibration_validation_and_relative_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config={'camera_calibration_file':'lens.json'}
            self.assertIsNone(load_calibration(config,root/'config.json','0')[0])
            atomic_json(root/'lens.json',calibration())
            self.assertIsNotNone(load_calibration(config,root/'config.json','0')[0])
            self.assertIsNone(load_calibration(config,root/'config.json','1')[0])
            data=calibration();data['camera_matrix'][0][0]=-4
            with self.assertRaises(ValueError): validate_calibration(data)
            data=calibration();data['dist_coeffs']=[float('nan')]*5
            with self.assertRaises(ValueError): validate_calibration(data)

    def test_actual_marker_detection_and_loss(self):
        data=calibration();data['dist_coeffs']=[0.]*5
        config=load_config(ROOT/'config.json')
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker=cv2.aruco.generateImageMarker(dictionary,7,240)
        points=projection(data,(.02,0.,.6),(math.pi-.2,.08,0.))
        transform=cv2.getPerspectiveTransform(np.float32([[0,0],[239,0],[239,239],[0,239]]),points.astype(np.float32))
        scene=cv2.warpPerspective(marker,transform,(640,480),borderValue=255)
        frame=cv2.cvtColor(scene,cv2.COLOR_GRAY2BGR)
        tracker=Tracker(config,'package_7',data)
        for i in range(6): state,_=tracker.update(frame,1+i*.05,(640,480))
        self.assertTrue(state['stable'])
        distance=state['target']['distance']
        self.assertTrue(distance['valid'],distance)
        self.assertAlmostEqual(distance['depth_m'],.6,delta=.015)
        lost,_=tracker.update(np.full_like(frame,255),1.35,(640,480))
        self.assertIsNone(lost['target'])
        self.assertFalse(lost['stable'])

    def test_consumer_rejects_stale_offline_and_invalid_range(self):
        now=time.monotonic()
        state={'schema_version':1,'target_name':'package_7','status':'tracking',
               'captured_monotonic':now,'boot_id':boot_id(),'live_source':True,
               'camera_calibrated':True,'stable':True,'target_visible':True,
               'ambiguous':False,'target_candidate_count':1,'aligned_for_pickup':False,
               'target':{'name':'package_7','method':'aruco','clipped':False,
                         'center_norm':[.5,.5],'width_fraction':.2,'horizontal_error':0.,
                         'distance':{'valid':True,'range_m':.5,'depth_m':.5,'reprojection_error_px':.2}}}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.json'
            atomic_json(path,state)
            self.assertEqual(read_range(path,'package_7',now_monotonic=now)[1],'ok')
            self.assertIsNone(read_range(path,'package_7',now_monotonic=now+1)[0])
            state['live_source']=False;atomic_json(path,state)
            self.assertIsNone(read_range(path,'package_7',now_monotonic=now)[0])
            state['live_source']=True;state['target']['distance']['range_m']=None;atomic_json(path,state)
            self.assertIsNone(read_range(path,'package_7',now_monotonic=now)[0])

    def test_calibration_fit_from_known_varied_views(self):
        data=calibration();rng=np.random.default_rng(81)
        objects=board_points((9,6),.02)
        views=[]
        for i in range(50):
            rv=np.array([rng.uniform(-.6,.6),rng.uniform(-.6,.6),rng.uniform(-.3,.3)])
            tv=np.array([rng.uniform(-.20,.08),rng.uniform(-.14,.04),rng.uniform(.35,.65)])
            points=cv2.projectPoints(objects,rv,tv,np.array(data['camera_matrix']),np.array(data['dist_coeffs']))[0]
            if (points[:,:,0]>10).all() and (points[:,:,0]<630).all() and (points[:,:,1]>10).all() and (points[:,:,1]<470).all():
                views.append(points)
        result=fit_calibration(views,(640,480))
        np.testing.assert_allclose(result['camera_matrix'],data['camera_matrix'],atol=.02)
        self.assertLess(result['rms_px'],.001)
        with self.assertRaisesRegex(ValueError,'diversity'):
            fit_calibration([views[0]]*20,(640,480))

    def test_printed_board_pdf_detects_expected_inner_corner_count(self):
        # Optional in the Pi environment; PDF rendering is a build-time check.
        try: import fitz
        except ImportError: self.skipTest('PDF renderer not installed on this system')
        doc=fitz.open(ROOT/'calibration/Checkerboard_9x6_20mm.pdf')
        pix=doc[0].get_pixmap(matrix=fitz.Matrix(1,1))
        rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3]
        points=find_board(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(9,6))
        self.assertIsNotNone(points)
        self.assertEqual(len(points),54)


if __name__=='__main__': unittest.main()
