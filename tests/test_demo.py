import sys, unittest, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weights import load
from server import process
from compress import prepare
from PIL import Image
from unittest.mock import patch


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()
        f = io.BytesIO()
        Image.linear_gradient("L").resize((128, 128)).save(f, "PNG")
        cls.data = f.getvalue()

    def test_targets(self):
        for t in (0.90, 0.95, 0.98):
            r = process(self.data, t, self.model)
            self.assertGreaterEqual(r["ssim"], t)
            self.assertTrue(r["file"])

    def test_lossless(self):
        with (
            patch("compress.structural_similarity", side_effect=[0.0, 1.0]),
            patch("compress.decide", return_value=([0], 0.0, 0.0)),
        ):
            r = process(self.data, 0.98, self.model)
            self.assertEqual(r["codec"], "PNG")

    def test_resize(self):
        im = prepare(Image.new("RGBA", (2048, 1024)))
        self.assertEqual(im.size, (1024, 512))
        self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))

    def test_small(self):
        with self.assertRaises(ValueError):
            prepare(Image.new("RGB", (8, 8)))
