"""绿底手图 → 笔尖在原点、沿笔轴摆正的精灵,可按需加长笔杆。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HANDS = Path(__file__).resolve().parents[2] / "assets" / "hands"
# 笔尖、笔尾(按图宽 500 量)、放大倍数、可插入笔杆的位置
ANCHOR = dict(pB=((25, 377), (480, 487), 1.72, 100), pC=((100, 228), (445, 605), 1.72, 60),
              rA=((30, 389), (480, 330), 1.7, 71), kA=((35, 170), (300, 435), 1.02, 100),
              eA=((125, 55), (185, 330), 1.5, 0))
BARREL = dict(pB=(-47, 39), pC=(-44, 41), rA=(-47, 53), kA=(-30, 30))
ORIGIN, SIZE = (60, 1500), (2900, 3000)


@lru_cache(maxsize=None)
def load(name, extend=0):
    """返回 (预乘 alpha 的 BGRA, 笔尖位置)。"""
    a, b, s, cut = ANCHOR[name]
    im = cv2.imread(str(HANDS / f"{name}.png")).astype(np.float32)
    q = im.shape[1] / 500
    a, b = np.array(a) * q, np.array(b) * q
    B, Gr, R = cv2.split(im)
    # 抠绿并去溢色
    al = 1 - np.clip((Gr - np.maximum(B, R) - 12) / 205, 0, 1)
    al = cv2.erode(np.where(al < .06, 0, al), np.ones((2, 2)))
    f = np.clip((im - (1 - al[..., None]) * np.array([0, 255, 0])) / np.maximum(al[..., None], .12), 0, 255)
    f[..., 1] = np.minimum(f[..., 1], f[..., 0] * .5 + f[..., 2] * .5)
    f[..., 0] = np.minimum(f[..., 0], f[..., 1] * 1.04 + 1)
    rgba = np.dstack([f * al[..., None], al * 255]).astype(np.float32)
    d = (b - a) / np.linalg.norm(b - a)
    if name != "eA":  # 笔尖:轴线附近最靠前的不透明点
        ys, xs = np.where(al > .6)
        p = np.c_[xs, ys] - a
        i = np.argmin(np.where(np.abs(p @ [-d[1], d[0]]) < 14 * q, p @ d, 1e9))
        a = np.array([xs[i], ys[i]], float)
        d = (b - a) / np.linalg.norm(b - a)
    x0, y0 = ORIGIN
    m = np.float32([[d[0] * s, d[1] * s, x0 - s * (a @ d)], [-d[1] * s, d[0] * s, y0 - s * (a @ [-d[1], d[0]])]])
    o = cv2.warpAffine(rgba, m, SIZE, flags=cv2.INTER_CUBIC).clip(0, 255)
    o[..., :3] = np.minimum(o[..., :3], o[..., 3:])
    if extend:
        c = int(x0 + cut * q * s)
        top, bot = [y0 + v for v in BARREL[name]]
        rows = np.arange(SIZE[1])
        col = o[:, c - 5:c - 1].mean(1)[np.clip(rows, top + 1, bot - 2)]
        col[:, 3] = 255
        cover = np.clip(np.minimum(rows - top, bot - rows) + .5, 0, 1)
        mid = np.repeat((col * cover[:, None])[:, None, :].astype(np.float32), extend, 1)
        mid[..., :3] *= 1 + .02 * np.sin(np.arange(extend) / 37.)[None, :, None]
        o = np.concatenate([o[:, :c], mid, o[:, c:SIZE[0] - extend]], 1)
    # 压暗、调色,和纸面光线一致
    ap = np.maximum(o[..., 3:] / 255, 1e-3)
    v = o[..., :3] / ap
    tint = np.array([.92, .92, 1.14]) if name == "rA" else np.array([.80, .87, .90])
    o[..., :3] = np.minimum(v * np.clip((v.mean(2, keepdims=True) / 165) ** .45, .5, 1.15) * tint, 255) * ap
    grey = o[..., :3].mean(2, keepdims=True)
    o[..., :3] = grey + (o[..., :3] - grey) * .95
    return o.clip(0, 255).astype(np.uint8), ORIGIN
