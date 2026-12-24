"""公共常量、工程配置和几何小工具。"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter as gauss
from scipy.ndimage import gaussian_filter1d as gauss1d

FRAME_W, FRAME_H, FPS = 1080, 1920, 30
SCALE = 1.2          # 工作照片 → 画布
FACE_HEIGHT = 330    # 工作照片里额头到下巴的像素数;所有笔宽和模糊半径都按它定
MAX_W, MAX_H = 840, 940

# 分区编号(前 6 个和 MediaPipe 分割模型一致)
BACKGROUND, HAIR, SKIN, FACE, CLOTH, ACCESSORY, LIGHT_CLOTH, HAND = range(8)
LABELS = dict(background=0, hair=1, skin=2, face=3, cloth=4, accessory=5, light_cloth=6, hand=7)

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

DEFAULTS = dict(
    tempo=1.0,             # 时长倍率:1 约 4 分钟,0.5 约 2 分钟
    music=None,            # 配乐文件路径;None 则成片无声
    hold=4.5,              # 结尾静帧秒数
    layout={},             # scale/ox/oy/crop/ref_scale/ref_x/ref_y,init 自动填
    tone=dict(
        skin=None,         # 肤色曲线:1 浅肤色,0 深肤色,None 自动
        hair_curl=None,    # 0 直发,1 小卷,None 自动
        hair_dark=None,    # 头发最深处的密度,None 按发色自动:黑发 .93,银发约 .63
        hair_range=.74,    # 头发亮部比暗部浅多少
        cloth_dark=.93,    # 深色衣服最深处的密度
        skin_detail=1.25,  # 五官、皱纹、胡茬的清晰度
        lift=.18,          # 橡皮提亮的力度
        wisps=None,        # 边缘散发强度 0–1,None 自动
    ),
    paint=[],              # 分区补丁:{"as": 名称, "polygon": [[x, y], ...], "smooth": 3, "outside": false}
    flow=[],               # 头发走向线
    locks=[],              # 额外的发丝线
    lines={},              # 按名称覆盖自动线稿:{"nose": [[[x, y], ...], ...]}
    skip_lines=[],         # 不画的线稿名称
    seed=11,
)


class Project:
    """一个工程目录:photo.png + project.json + cache/。"""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = self.root / "cache"
        self.file = self.root / "project.json"
        if not self.file.exists():
            raise SystemExit(f"找不到 {self.file},先运行 init")
        raw = json.loads(self.file.read_text("utf-8"))
        unknown = set(raw) - set(DEFAULTS)
        bad_tone = set(raw.get("tone", {})) - set(DEFAULTS["tone"])
        if unknown or bad_tone:
            raise SystemExit(f"project.json 里有不认识的字段:{sorted(unknown | bad_tone)}")
        self.cfg = {**DEFAULTS, **raw, "tone": {**DEFAULTS["tone"], **raw.get("tone", {})}}
        for item in self.cfg["paint"]:
            if item.get("as") not in LABELS:
                raise SystemExit(f"paint 的 as 只能是 {list(LABELS)}")
        if not .4 <= self.cfg["tempo"] <= 2:
            raise SystemExit("tempo 要在 0.4 到 2 之间")
        lay = self.cfg["layout"]
        self.scale, self.ox, self.oy = lay["scale"], lay["ox"], lay["oy"]
        self.crop, self.ref_scale, self.ref_x, self.ref_y = lay["crop"], lay["ref_scale"], lay["ref_x"], lay["ref_y"]
        self.photo = cv2.imread(str(self.root / "photo.png"))[:, :, :3]
        self.h, self.w = self.photo.shape[:2]

    def tone(self, key):
        return self.cfg["tone"][key]

    @property
    def matrix(self):
        return np.float32([[self.scale, 0, self.ox], [0, self.scale, self.oy]])

    def to_canvas(self, p):
        return np.asarray(p, float) * self.scale + [self.ox, self.oy]

    def to_ref(self, p):
        return np.asarray(p, float) * self.ref_scale + [self.ref_x, self.ref_y]

    def up(self, a):
        """工作照片坐标的图 → 画布坐标。"""
        return cv2.warpAffine(a.astype(np.float32), self.matrix, (FRAME_W, FRAME_H), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    def down(self, a):
        return cv2.warpAffine(a.astype(np.float32), self.matrix, (self.w, self.h),
                              flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)

    def load(self, name):
        path = self.cache / name
        if not path.exists():
            raise SystemExit(f"缺少 {path},先运行前一步")
        return np.load(path)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ellipse_kernel(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def resample(p, step=2., closed=False):
    p = np.asarray(p, float)
    if closed:
        p = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], max(16, int(d[-1] / step)))
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def smooth(p, s=3, closed=False):
    """等距重采样后平滑;开放曲线保持首尾不动。"""
    q = resample(p, closed=closed)
    r = gauss1d(q, s, axis=0, mode="wrap" if closed else "nearest")
    if not closed:
        r[0], r[-1] = q[0], q[-1]
    return r


def length(p):
    return float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum())


def polygon_mask(p, shape, s=0):
    m = np.zeros(shape, np.uint8)
    q = smooth(p, s, True) if s else np.asarray(p, float)
    cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return m > 0


def contours(mask, s=0., min_area=0, mode=cv2.RETR_EXTERNAL):
    """掩膜外轮廓,按面积从大到小;s 是先行模糊的半径。"""
    m = np.pad(gauss(mask.astype(float), s) if s else mask.astype(float), 1)
    cs = cv2.findContours((m > .5).astype(np.uint8), mode, cv2.CHAIN_APPROX_NONE)[0]
    cs = [c for c in cs if cv2.contourArea(c) > min_area]
    return [c[:, 0].astype(float) - 1 for c in sorted(cs, key=cv2.contourArea, reverse=True)]


def runs(p, ok, min_points=20):
    """闭合轮廓里连续满足条件的几段。"""
    p, ok = np.asarray(p), np.asarray(ok, bool)
    if ok.all():
        return [np.vstack([p, p[:1]])]
    j = int(np.argmin(ok))
    p, ok = np.roll(p, -j, 0), np.roll(ok, -j)
    out, start = [], None
    for i, o in enumerate(np.r_[ok, False]):
        if o and start is None:
            start = i
        elif not o and start is not None:
            if i - start > min_points:
                out.append(p[start:i])
            start = None
    return out


def sample(img, p):
    """按最近像素取值,越界夹到边缘。"""
    p = np.asarray(p)
    x = np.clip(np.round(p[..., 0]).astype(int), 0, img.shape[1] - 1)
    y = np.clip(np.round(p[..., 1]).astype(int), 0, img.shape[0] - 1)
    return img[y, x]
