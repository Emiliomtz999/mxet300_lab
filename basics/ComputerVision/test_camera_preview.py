"""Checks for SSH preview, startup diagnostics, and invalidation on failure."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2

from delivery_vision import demo_frame, output_lock, parse_args, run
from vision_core import load_config
from vision_io import atomic_json, read_target
from vision_web import PreviewServer

ROOT = Path(__file__).resolve().parents[1]


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.status = self.folder / 'status.json'
        self.preview = self.folder / 'preview.jpg'
        self.mask = self.folder / 'mask.jpg'

    def args(self, *extra):
        return parse_args(['--config',str(ROOT/'config.json'), '--output',str(self.status),
                           '--preview',str(self.preview), '--mask-preview',str(self.mask),
                           '--max-frames','6', *extra])

    def quiet_run(self, args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = run(args)
        return code, out.getvalue()

    def test_demo_does_not_open_camera_and_never_becomes_live(self):
        published = []
        def save(path, state, **kw):
            published.append(json.loads(json.dumps(state)))
            atomic_json(path,state,**kw)
        with patch('delivery_vision.cv2.VideoCapture') as capture, patch('delivery_vision.atomic_json',side_effect=save):
            code, log = self.quiet_run(self.args('--demo'))
        capture.assert_not_called()
        self.assertEqual(code,0)
        self.assertIn('OFFLINE DEMO',log)
        self.assertIn('Frame 5: tracking',log)
        self.assertTrue(any(s['stable'] for s in published))
        self.assertTrue(all(not s['live_source'] for s in published))
        self.assertEqual(published[-1]['status'],'stopped')
        self.assertIsNone(read_target(self.status,'lab_color')[0])
        self.assertIsNotNone(cv2.imread(str(self.preview)))
        self.assertIsNotNone(cv2.imread(str(self.mask)))
        for path in (self.status,self.preview,self.mask):
            self.assertEqual(path.stat().st_mode & 0o777,0o644)

    def test_camera_open_failure_publishes_reason_and_releases(self):
        capture = MagicMock()
        capture.isOpened.return_value = False
        with patch('delivery_vision.cv2.VideoCapture',return_value=capture):
            with self.assertRaises(OSError):
                self.quiet_run(self.args())
        state=json.loads(self.status.read_text())
        self.assertEqual(state['status'],'camera_error')
        self.assertIn('Could not open',state['error'])
        self.assertFalse(state['stable'])
        capture.release.assert_called_once()

    def test_ssh_show_explains_browser_alternative(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'--web'):
                self.quiet_run(self.args('--show'))

    def test_temporary_hsv_disables_old_pickup_calibration(self):
        args=self.args('--demo','--hsv','100','100','70','130','255','255')
        self.quiet_run(args)
        state=json.loads(self.status.read_text())
        self.assertEqual(state['hsv_ranges'],[[[100,100,70],[130,255,255]]])
        self.assertFalse(state['pickup_calibrated'])

    def test_lock_rejects_second_writer_without_touching_status(self):
        self.status.write_text('existing writer')
        with output_lock(self.status):
            with self.assertRaisesRegex(RuntimeError,'Another detector'):
                with output_lock(self.status):
                    self.fail('Acquired competing lock')
        self.assertEqual(self.status.read_text(),'existing writer')
        with output_lock(self.status):
            pass

    def test_runtime_json_permissions_survive_atomic_replacement(self):
        for i in range(2):
            atomic_json(self.status,{'frame_id':i},mode=0o644)
            self.assertEqual(self.status.stat().st_mode&0o777,0o644)
        self.assertEqual(json.loads(self.status.read_text())['frame_id'],1)

    def test_web_routes_images_hsv_and_no_arbitrary_file_access(self):
        server=PreviewServer('127.0.0.1',0)
        self.addCleanup(server.close)
        url=f'http://127.0.0.1:{server.port}'
        with urlopen(url+'/') as response:
            self.assertIn(b'Delivery camera',response.read())
        with self.assertRaises(HTTPError) as ctx:
            urlopen(url+'/preview.jpg')
        self.assertEqual(ctx.exception.code,404)
        frame=demo_frame(load_config(ROOT/'config.json')['profiles']['lab_color'],0)
        server.update({'status':'tracking','live_source':False},frame,frame,frame[:,:,0])
        with urlopen(url+'/status.json') as response:
            state=json.load(response)
        self.assertTrue(state['preview_available'])
        self.assertFalse(state['live_source'])
        with urlopen(url+'/preview.jpg?t=1') as response:
            self.assertEqual(response.headers['Content-Type'],'image/jpeg')
            self.assertEqual(response.read()[:2],b'\xff\xd8')
        with urlopen(url+'/sample?x=0.5&y=0.5') as response:
            sample=json.load(response)
        self.assertTrue(15<=sample['hsv'][0]<=80)
        for path,code in [('/sample?x=nan&y=0.5',400),('/sample?x=2&y=0',400),('/../config.json',404)]:
            with self.assertRaises(HTTPError) as ctx:
                urlopen(url+path)
            self.assertEqual(ctx.exception.code,code)

    def test_entry_point_help_is_not_silent(self):
        result=subprocess.run([sys.executable,str(ROOT/'delivery_vision.py'),'--help'],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('3.0-calibrated-marker-range',result.stdout)
        self.assertIn('--web',result.stdout)
        self.assertIn(sys.executable,result.stdout)

    def test_invalid_config_exits_nonzero_and_explains(self):
        result=subprocess.run([sys.executable,str(ROOT/'delivery_vision.py'),'--config',str(self.folder/'missing.json'),'--output',str(self.status)],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Vision error:',result.stderr)
        self.assertIn('missing.json',result.stderr)

    def test_diagnostic_checks_package_without_accessing_camera(self):
        result=subprocess.run([sys.executable,str(ROOT/'camera_check.py')],capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('entry point and command-line parser',result.stdout)
        self.assertIn('Camera hardware not tested',result.stdout)


if __name__=='__main__':
    unittest.main()
