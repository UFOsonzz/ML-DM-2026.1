"""Check feature caches, mining, model slicing and cached/direct inference parity."""
import json
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import train_enhanced as enhanced
from pipeline import detections


class EnhancedTests(unittest.TestCase):
    def test_large_input_resize_and_output_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/'large.png'
            Image.new('RGB', (1280, 640), 'gray').save(source)
            (folder/'config.json').write_text(json.dumps({'head': {'context_penalty': 0}}))

            def fake_detect(binary, gray, color, models):
                with Image.open(gray) as im:
                    self.assertEqual(im.size, (640, 320))
                with Image.open(color) as im:
                    self.assertEqual(im.size, (640, 320))
                return [{'box': [10, 20, 30, 40], 'head_score': 1,
                         'helmet_score': 1, 'label': 1}]

            args = SimpleNamespace(models=folder, image=source, binary=Path('unused'),
                                   output=folder/'result.png')
            with patch.object(enhanced, 'detect', side_effect=fake_detect):
                enhanced.predict(args)
            result = json.loads((folder/'result.json').read_text())
            self.assertEqual(result['detections'][0]['box'], [20, 40, 60, 80])
            with Image.open(args.output) as im:
                self.assertEqual(im.size, (1280, 640))

    def test_bike_context_uses_selected_model_nms(self):
        frame = {'boxes': np.asarray([[130, 50, 10, 20]], np.float32),
                 'bike_boxes': np.asarray([[0, 100, 100, 100], [10, 100, 100, 100]], np.float32),
                 'bike_scores': np.asarray([[1, 0], [.9, 2]], np.float32)}
        # B belongs to another model's proposal prefix; selected model suppresses it.
        self.assertEqual(enhanced.support(frame, 0, 0).tolist(), [False])
        self.assertEqual(enhanced.support(frame, 1, 0).tolist(), [True])

    def test_threshold_and_cap(self):
        boxes = np.asarray([[0, 0, 10, 10], [1, 1, 10, 10],
                            [30, 0, 10, 10], [60, 0, 10, 10]], np.float32)
        scores = np.asarray([1, .9, .5, -.1], np.float32)
        self.assertEqual(enhanced.keep_indices(boxes, scores, scores >= 0), [0, 2])
        self.assertEqual(enhanced.keep_indices(boxes, scores, scores >= 2), [])

    def test_model_eligibility_masks(self):
        models = [{'role': 'global', 'id': 'g'}, {'role': 'small', 'id': 's'}]
        frame = {'boxes': np.asarray([[0, 0, 20, 20], [40, 0, 20, 20]], np.float32),
                 'small': np.asarray([True, True]), 'all_mask': np.asarray([1, 2], np.uint64),
                 'coarse_mask': np.asarray([1, 0], np.uint64),
                 'head_scores': np.asarray([[2, 5], [1, 4]], np.float32),
                 'helmet_scores': np.zeros((2, 0), np.float32)}
        setting = {'global_id': 'g', 'small_id': 's', 'small_enabled': True,
                   'global_threshold': 0, 'small_threshold': 0, 'hires': True}
        pred = enhanced.predict_rows([{'image': 'a'}], [frame], models, setting)['a']
        self.assertEqual(len(pred), 1)
        self.assertEqual(pred[0]['box'][0], 40)
        setting['hires'] = False
        self.assertEqual(enhanced.predict_rows([{'image': 'a'}], [frame], models, setting)['a'], [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'scan.tsv'
            mask = (1 << 59) | 1
            path.write_text(f'G 0 1 1 0\nH 0 0 0 20 20 1 0 {mask} {mask} 2\n')
            scanned = enhanced.load_scan([{'image': 'a'}], path, models[:1])
            self.assertEqual(int(scanned[0]['all_mask'][0]), mask)

    def test_cpp_cache_mining_and_inference(self):
        binary = Path(os.environ.get('HELMET_ENHANCED_BINARY', ROOT/'build/release/enhanced_cli'))
        if not binary.exists():
            self.skipTest('Build enhanced_cli to run the native integration test')
        binary = binary.resolve()
        env = dict(os.environ, OMP_NUM_THREADS='2', OMP_DYNAMIC='FALSE')

        def run(*args, threads=None):
            settings = env if threads is None else dict(env, OMP_NUM_THREADS=str(threads))
            return subprocess.run([str(binary), *map(str, args)], env=settings,
                                  capture_output=True, text=True, check=True).stdout

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(123)
            rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(folder/'input.ppm')
            Image.fromarray(rgb).convert('L').save(folder/'input.pgm')
            records = [{'image': 'a', 'objects': [{'box': [12, 4, 24, 28], 'label': 1},
                                                {'box': [40, 6, 16, 20], 'label': -1}]}]
            manifest = folder/'frames.txt'
            manifest.write_text(f'{json.dumps(str(folder/"input.pgm"))} '
                                f'{json.dumps(str(folder/"input.ppm"))} '
                                '2 12 4 24 28 1 40 6 16 20 -1 1 8 28 48 30\n')
            stats = json.loads(run('extract', manifest, folder/'features'))
            self.assertGreater(stats['helmet_samples'], 0)
            models = []
            for role, offset, dim in [('global', 0, 1764), ('small', 0, 1764),
                                      ('bike', 0, 1764), ('helmet', 1764, 2064)]:
                path = folder/(role+'.svm')
                result = json.loads(run('fit', folder/'features'/(role+'.hog'),
                                        path, offset, dim, .01, 1000))
                self.assertTrue(result['converged'])
                models.append({'role': role, 'id': role, 'offset': offset,
                               'dim': dim, 'path': str(path)})
            bank = enhanced.bank_file(models, folder/'deployment.bank')
            self.assertNotIn(str(folder), bank.read_text())
            mined = json.loads(run('mine', manifest, folder/'mined', bank))
            self.assertEqual(mined['helmet_samples'], 0)
            header = struct.unpack('QQQ', (folder/'mined/helmet.hog').read_bytes())
            self.assertEqual(header, (0x454e48414e434531, 0, 3828))
            target = folder/'scan.tsv'
            run('scan', manifest, bank, target, 1)
            data = enhanced.load_scan(records, target, models)
            for hires, small, penalty in [(True, True, 0), (False, False, 0), (True, True, .5)]:
                head = {'global_id': 'global', 'small_id': 'small', 'bike_id': 'bike',
                        'global_threshold': -100, 'small_threshold': -100,
                        'small_enabled': small, 'hires': hires,
                        'context_penalty': penalty, 'bike_threshold': 0}
                classifier = {'id': 'helmet', 'threshold': 0}
                config = {'enhanced': True, 'feature_schema': enhanced.SCHEMA,
                          'head': head, 'classifier': classifier}
                (folder/'config.json').write_text(json.dumps(config))
                cached = enhanced.predict_rows(records, data, models, head, classifier)['a']
                direct = enhanced.detect(binary, folder/'input.pgm', folder/'input.ppm', folder)
                public = detections(binary, folder/'input.pgm', folder/'head.svm',
                                    folder/'unused.svm', 'plain', 0, 3, config,
                                    rgb_path=folder/'input.ppm')
                self.assertGreater(len(direct), 0)
                self.assertLessEqual(len(direct), 3)
                for actual in [direct, public]:
                    self.assertEqual(len(actual), len(cached))
                    for a, b in zip(actual, cached):
                        np.testing.assert_allclose(a['box'], b['box'], rtol=0, atol=1e-5)
                        np.testing.assert_allclose([a['head_score'], a['helmet_score'], a['label']],
                                                   [b['head_score'], b['helmet_score'], b['label']],
                                                   rtol=0, atol=2e-5)
                cmd = ['detect', folder/'input.pgm', folder/'input.ppm', bank,
                       'global', 'small', 'helmet', 'bike', -100, -100, 0, penalty,
                       0, int(small), int(hires)]
                self.assertEqual(run(*cmd, threads=1), run(*cmd, threads=4))
                cmd[8] = cmd[9] = 1e6
                self.assertEqual(run(*cmd).strip(), '')
            # Exercise the public Python command entry points with the portable bank.
            dataset = [{**records[0], 'image': 'input.pgm',
                        'source': str(folder/'input.ppm'), 'split': 'test'}]
            (folder/'dataset.json').write_text(json.dumps(dataset))
            config['dataset_sha256'] = hashlib.sha256((folder/'dataset.json').read_bytes()).hexdigest()
            (folder/'config.json').write_text(json.dumps(config))
            public = [sys.executable, str(ROOT/'src/pipeline.py'), '--binary', str(binary)]
            subprocess.run([*public, 'evaluate', '--data', str(folder), '--models', str(folder),
                            '--output', str(folder/'evaluated')], env=env, capture_output=True, check=True)
            predictions = json.loads((folder/'evaluated/predictions_test_plain.json').read_text())
            self.assertEqual(len(predictions['input.pgm']), len(direct))
            subprocess.run([*public, 'predict', str(folder/'input.ppm'), '--models', str(folder),
                            '--output', str(folder/'prediction.png')], env=env, capture_output=True, check=True)
            predictions = json.loads((folder/'prediction.json').read_text())['detections']
            self.assertEqual(predictions, direct)


if __name__ == '__main__':
    unittest.main()
