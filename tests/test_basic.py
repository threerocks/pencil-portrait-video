"""不需要照片和模型的快速测试:python -m unittest discover tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "pencil-portrait-video" / "scripts"))
from pencil import common, lines, plan, render, sprites  # noqa: E402

LAYOUT = dict(scale=1.2, ox=100, oy=700, crop=300, ref_scale=.7, ref_x=200, ref_y=22)


def project(tmp, **cfg):
    cv2.imwrite(f"{tmp}/photo.png", np.full((300, 200, 3), 128, np.uint8))
    Path(tmp, "project.json").write_text(json.dumps({"layout": LAYOUT, **cfg}))
    return common.Project(tmp)


class Config(unittest.TestCase):
    def test_unknown_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            for bad in (dict(temp=1), dict(tone=dict(skn=1)), dict(tempo=9), dict(paint=[{"as": "hat", "polygon": []}])):
                with self.assertRaises(SystemExit):
                    project(t, **bad)

    def test_down_reverses_up(self):
        with tempfile.TemporaryDirectory() as t:
            pr = project(t)
            a = common.gauss(np.random.default_rng(0).random((300, 200)), 5)
            back = pr.down(pr.up(a))
            self.assertLess(np.abs(back - a)[10:-10, 10:-10].max(), .02)


class Geometry(unittest.TestCase):
    def test_smooth_keeps_ends(self):
        p = [[0, 0], [50, 40], [100, 0]]
        q = common.smooth(p, 5)
        np.testing.assert_allclose(q[[0, -1]], [[0, 0], [100, 0]])

    def test_runs_wrap_around(self):
        p = np.c_[np.arange(100), np.zeros(100)]
        r = common.runs(p, (p[:, 0] < 30) | (p[:, 0] >= 70), 10)
        self.assertEqual([len(x) for x in r], [60])

    def test_longest_path(self):
        m = np.zeros((20, 60), bool)
        m[10, 5:55] = m[10:14, 30] = True
        self.assertEqual(len(lines.longest_path(m)), 50)

    def test_line_budget(self):
        E = {f"n{i}": [np.array([[0, 0], [900., 0]])] for i in range(60)}
        total = sum(a + b for a, b in plan.line_times(E, 1.).values())
        self.assertAlmostEqual(total, plan.LINES_BUDGET, places=3)


class Render(unittest.TestCase):
    def test_split_covers_every_frame(self):
        for k in (1, 3, 8):
            cuts = render.split_even(6400, k)
            self.assertEqual((cuts[0], cuts[-1], len(cuts)), (0, 6400, k + 1))
            self.assertEqual(cuts, sorted(cuts))

    def test_pen_tip_is_at_origin(self):
        for name in ("pB", "pC", "rA", "kA"):
            img, (x, y) = sprites.load(name, 0)
            self.assertGreater(img[y - 12:y + 13, x:x + 40, 3].max(), 150, name)
            self.assertLess(img[y - 200:y + 200, :x - 15, 3].max(), 60, name)


if __name__ == "__main__":
    unittest.main()
