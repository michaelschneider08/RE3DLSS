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
        diffuse = shader('kRtShadeDiffuse')
        shade = shader('kRtShadeSpecular')
        compose = shader('kRtUpscale')
        for index in (1, 2):
            capture = (ROOT / f'docs/captures/RE3DLSS-frame-{index}.txt').read_text()
            pending = None
            gi = None
            pairs = 0
            for code, body in re.findall(r'DISPATCH cs(\w+)[^\n]*\n((?:      [^\n]*\n)+)', capture):
                if code not in (diffuse, shade, compose):
                    continue
                views = {slot: (res, size, fmt) for slot, res, size, fmt in
                         re.findall(r'(\w+) space0 = (#\w+) tex (\d+x\d+) (\w+)', body)}
                if code == diffuse:
                    gi = (views['u0'], views['u1'])
                elif code == shade:
                    self.assertEqual(views['u0'][2], 'r32uint')
                    self.assertEqual(views['u0'][1:], views['u1'][1:])
                    pending = views['u0']
                else:
                    self.assertIsNotNone(pending)
                    self.assertEqual(views['t7'][1:], pending[1:])
                    self.assertEqual((views['t5'], views['t6']), gi)
                    self.assertEqual(views['t5'][2], 'r32uint')
                    self.assertEqual(views['t6'][2], 'rgba16f')
                    self.assertEqual(views['t5'][1], views['t6'][1])
                    gi = None
                    self.assertEqual(views['t0'][1], views['t2'][1])
                    self.assertEqual(views['t0'][1], views['t3'][1])
                    self.assertIn('b0 space0', body)
                    pending = None
                    pairs += 1
            self.assertGreater(pairs, 0)
            self.assertIsNone(pending)


    def test_display_size_without_present(self):
        source = (ROOT / 'src/upscaler.cpp').read_text()
        def shader(name):
            return re.search(rf'{name} = 0x([0-9a-f]+);', source)[1]
        for index, expected in [(1, '3840x2160'), (2, '1920x1080')]:
            capture = (ROOT / f'docs/captures/RE3DLSS-frame-{index}.txt').read_text()
            draws = re.findall(r'FULLSCREEN ps(\w+) .*?viewport (\d+x\d+) .*?-> .*?tex (\d+x\d+)', capture)
            outputs = [(vp,tex) for ps,vp,tex in draws if ps == shader('kOutputPs')]
            self.assertGreater(len(outputs), 0)
            self.assertTrue(all(vp == tex == '3840x2160' for vp,tex in outputs))
            self.assertIn((shader('kTaaPs'), expected, expected), draws)
            if index == 2:
                self.assertIn((shader('kCopyPs'), '3840x2160', '3840x2160'), draws)

    def test_gi_roundtrip(self):
        # Compare the GI inverse with the RGB reconstruction in cs4e928452.
        import struct
        def half(x):
            return struct.unpack('e',struct.pack('e',x))[0]
        for rgb in [(0,0,0), (1,0,0), (0,1,0), (0,0,1), (.03,.1,.25), (.4,.4,.4)]:
            r,g,b = rgb
            y = (r+2*g+b)/4
            for directional in (0, 0.2*y, -0.5*y):
                dc = (0.5*y-directional)/0.8862269
                scale = (dc+1e-6)/max(0.2820948*y,1e-7)
                co,cg = half((r-b)*scale),half(2*(g-y)*scale)
                lum = 2*(directional+0.8862269*half(dc))
                k = 0.5*0.2820948*lum/(half(dc)+1e-6)
                for expected,actual in zip(rgb,(lum+k*(co-cg),lum+k*cg,lum-k*(co+cg))):
                    self.assertAlmostEqual(expected,actual,delta=0.001)


if __name__ == '__main__':
    unittest.main()
