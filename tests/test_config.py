import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NORD = ROOT / 'devices/nord.yaml'
MANIFEST = ROOT / 'pack/manifest.json'
PROFILE = 'isa: dotprod\nram_kb: 12000000\ncores:\n  - [0, 1000]\n'


class ConfigTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.profile = Path(folder.name) / 'phone.yaml'
        self.manifest = Path(folder.name) / 'manifest.json'

    def mkargs(self, *args, profile=NORD, error=False):
        result = subprocess.run([sys.executable, '-B', ROOT / 'phone/mkargs.py', profile, *args],
                                capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertTrue(result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            return result.stderr
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_nord_defaults(self):
        out = self.mkargs()
        self.assertIn('export NORD_TOPK=8\n', out)
        self.assertEqual(json.loads(MANIFEST.read_text())['env']['NORD_TOPK'], '8')
        self.assertIn('--nvq-hot 192 ', out)
        self.assertIn('CTX=16384\n', out)
        self.assertIn('--ctx 16384 ', out)
        self.assertIn('--cpus 7,6,0,1,2,3 ', out)
        self.assertIn('export NORD_PREFILL_CPUS=4,5\n', out)

    def test_topk_precedence(self):
        self.assertIn('export NORD_TOPK=4\n', self.mkargs('--topk', '4'))
        pack = json.loads(MANIFEST.read_text())
        pack['env']['NORD_TOPK'] = '4'
        self.manifest.write_text(json.dumps(pack))
        self.profile.write_text(PROFILE + 'topk: 8\n')
        for args, profile, expected in [([], NORD, 4), ([], self.profile, 8),
                                        (['--topk', '4'], self.profile, 4)]:
            with self.subTest(args=args, expected=expected):
                out = self.mkargs(self.manifest, *args, profile=profile)
                self.assertEqual([s for s in out.splitlines() if s.startswith('export NORD_TOPK=')],
                                 [f'export NORD_TOPK={expected}'])
                self.assertIn('export NORD_COLDLAST=1\n', out)

    def test_invalid_topk_and_flags(self):
        for args in [('--topk', '6'), ('--topk',), ('--top', '4'), ('--unknown',), ('--ctx', 'bad')]:
            with self.subTest(args=args):
                self.mkargs(*args, error=True)
        self.profile.write_text(PROFILE + 'topk: 4; echo bad\n')
        self.mkargs(profile=self.profile, error=True)

    def test_no_room_for_auto_cache(self):
        # A zero-sized cache would make the engine load *all* experts.
        for ctx in ['240000', '1048576']:
            with self.subTest(ctx=ctx):
                self.mkargs('--ctx', ctx, error=True)
        self.profile.write_text('isa: dotprod\nram_kb: 5000000\ncores:\n  - [0, 1000]\n')
        self.mkargs(profile=self.profile, error=True)

    def test_context_and_hot_precedence(self):
        self.profile.write_text(PROFILE + 'ctx: 32768\nhot_target: 128\n')
        out = self.mkargs(profile=self.profile)
        self.assertIn('--nvq-hot 128 ', out)
        self.assertIn('CTX=32768\n', out)
        out = self.mkargs('--hot', '160', '--ctx', '8192', profile=self.profile)
        self.assertIn('--nvq-hot 160 ', out)
        self.assertIn('CTX=8192\n', out)
        self.assertIn('--ctx 8192 ', out)

    def test_one_override_sizes_the_other(self):
        self.assertIn('CTX=94208\n', self.mkargs('--hot', '128'))
        self.assertIn('--nvq-hot 144 ', self.mkargs('--ctx', '65536'))

    def test_explicit_budget(self):
        # Exactly the pack's fixed bytes + 8192 tokens + one hot expert/layer.
        self.profile.write_text(PROFILE.replace('12000000', '5099058'))
        self.assertIn('--nvq-hot 1 ', self.mkargs('--hot', '1', '--ctx', '8192', profile=self.profile))
        self.mkargs('--hot', '1', '--ctx', '8193', profile=self.profile, error=True)
        self.mkargs('--hot', '200', error=True)  # no space for minimum context on Nord
        self.mkargs('--hot', '192', '--ctx', '65536', error=True)

    def test_invalid_sizes(self):
        for value in ('0', '-1', '257', '1;echo'):
            with self.subTest(hot=value):
                self.mkargs('--hot', value, error=True)
        for line in ('hot_target: 0', 'hot_target: 1.2', 'ctx: 8191', 'ctx: 1048577', 'ctx: 8192$(id)'):
            with self.subTest(line=line):
                self.profile.write_text(PROFILE + line + '\n')
                self.mkargs(profile=self.profile, error=True)

    def test_explicit_cpus_replace_auto_selection(self):
        out = self.mkargs('--cpus', '5,7,2')
        self.assertIn('--cpus 5,7,2 ', out)
        self.assertNotIn('NORD_PREFILL_CPUS', out)

    def test_invalid_cpus(self):
        for cpus in ('', '7,', '7,,6', '7,7', '0,8', '-1', '7,6;echo bad', '7,$(id)'):
            with self.subTest(cpus=cpus):
                self.assertIn('core', self.mkargs('--cpus', cpus, error=True))

    def test_invalid_cores_in_profile(self):
        for row in ('', '[0, 2000]', '[-1, 1000]', '[1024, 1000]', '[1, broken]', '[1, 1000] extra'):
            with self.subTest(row=row):
                profile = PROFILE + f'  - {row}\n' if row else PROFILE.split('  -')[0]
                self.profile.write_text(profile)
                self.mkargs(profile=self.profile, error=True)
