"""Check the RT hook assumptions against the two RE3 captures. No GPU required."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RayBindings(unittest.TestCase):
    def test_reflection_passes(self):
        source = (ROOT / 'src/upscaler.cpp').read_text()
        def shader(name):
            return re.search(rf'{name} = 0x([0-9a-f]+);', source)[1]
        shade = shader('kRtShadeSpecular')
        compose = shader('kRtUpscale')
        for index in (1, 2):
            capture = (ROOT / f'docs/captures/RE3DLSS-frame-{index}.txt').read_text()
            pending = None
            pairs = 0
            for code, body in re.findall(r'DISPATCH cs(\w+)[^\n]*\n((?:      [^\n]*\n)+)', capture):
                if code not in (shade, compose):
                    continue
                views = {slot: (res, size, fmt) for slot, res, size, fmt in
                         re.findall(r'(\w+) space0 = (#\w+) tex (\d+x\d+) (\w+)', body)}
                if code == shade:
                    self.assertEqual(views['u0'][2], 'r32uint')
                    self.assertEqual(views['u0'][1:], views['u1'][1:])
                    pending = views['u0']
                else:
                    self.assertIsNotNone(pending)
                    self.assertEqual(views['t7'][1:], pending[1:])
                    self.assertEqual(views['t0'][1], views['t2'][1])
                    self.assertEqual(views['t0'][1], views['t3'][1])
                    self.assertIn('b0 space0', body)
                    pending = None
                    pairs += 1
            self.assertGreater(pairs, 0)
            self.assertIsNone(pending)


if __name__ == '__main__':
    unittest.main()
