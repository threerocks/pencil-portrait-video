"""自动线稿:从关键点、分区轮廓和头发方向场得到要画的线。坐标都是工作照片坐标。"""
import cv2
import numpy as np

from .common import (ACCESSORY, CLOTH, FACE, HAIR, HAND, LIGHT_CLOTH, OVAL, SKIN, contours, ellipse_kernel, gauss,
                     length, runs, sample, smooth)

GUIDES = ("circle", "vline", "h1", "h2", "h3")   # 辅助线,起形后擦掉
ORDER = ("circle", "vline", "h1", "h2", "h3", "jawL", "jawR", "hairL", "hairR", "fringe", "browL", "browR", "eyeL",
         "eyeR", "glasses", "nose", "lips", "ears", "jewelry", "hair_sides", "neck", "clothes", "handL", "handR",
         "folds", "strands")
NAMES_ZH = dict(circle="头部圆", vline="中轴线", h1="眼线", h2="鼻线", h3="嘴线", jawL="左下颌", jawR="右下颌",
                hairL="头发外形左", hairR="头发外形右", fringe="发际线", browL="左眉", browR="右眉", eyeL="左眼",
                eyeR="右眼", glasses="眼镜", nose="鼻子", lips="嘴", ears="耳朵", jewelry="饰品", hair_sides="两侧头发",
                neck="脖子", clothes="衣服外形", handL="左手", handR="右手", folds="衣褶", strands="发丝走向")


def bow(a, b, c):
    t = np.linspace(-1, 1, 60)
    return smooth(np.c_[np.linspace(a[0], b[0], 60), np.linspace(a[1], b[1], 60) + c * (1 - t ** 2)], 3)


def eye(face, up, lo, ic, ring):
    pick = lambda ids: face[list(ids)]
    r = np.linalg.norm(pick(ring) - face[ic], axis=1).mean()
    lid = np.vstack([pick(up), pick(lo)[::-1]]).astype(np.float32)
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    iris = face[ic] + r * np.c_[np.cos(t), np.sin(t)]
    seen = [cv2.pointPolygonTest(lid, (float(a), float(b)), False) >= 0 for a, b in iris]
    return ([smooth(pick(up), 2), smooth(pick(lo), 2)] + (runs(iris, seen, 6) if any(seen) else [])
            + [smooth(pick(up)[1:] + [0, -9], 3)])


def outline(hair, person, centre, ymax):
    """头发外轮廓上半圈,从左到右。"""
    src = contours(hair, 2, 3000) or contours(person, 2, 3000)
    if not src:
        return None
    p = src[0]
    p = p[p[:, 1] < ymax]
    ang = np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0])
    rad = np.hypot(*(p - centre).T)
    out, edges = [], np.linspace(-np.pi, .35, 105)
    edges = edges[edges <= np.pi]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ang >= a) & (ang < b)
        if m.any():
            out.append(p[np.where(m)[0][np.argmax(rad[m])]])
    left = p[(ang > np.pi - .35)]
    if len(left):  # 左侧低于中心的一小段
        out = [left[np.argmax(np.hypot(*(left - centre).T))]] + out
    out = np.array(out)
    # 半径突然变小,说明已经拐到头发内侧,从那里截断
    rad, mid = np.hypot(*(out - centre).T), len(out) // 2
    drop = np.where(rad[1:] < .86 * rad[:-1])[0]
    right, left = drop[drop >= mid], np.where(rad[:-1] < .86 * rad[1:])[0]
    left = left[left < mid]
    out = out[left.max() + 1 if len(left) else 0:right.min() + 1 if len(right) else len(out)]
    return smooth(out, 5) if len(out) > 12 else None


def streamline(angle, mask, p, steps):
    """沿方向场双向走,出了掩膜就停。"""
    out = [np.array(p, float)]
    for back in (0, np.pi):
        t, q, h = sample(angle, np.array(p)) + back, np.array(p, float), []
        for _ in range(steps):
            n = sample(angle, q)
            n = n if np.cos(n - t) > 0 else n + np.pi
            if np.cos(n - t) < .6:
                break
            t, q = n, q + 3 * np.array([np.cos(n), np.sin(n)])
            if not sample(mask, q):
                break
            h.append(q.copy())
        out = out + h if not back else h[::-1] + out
    return np.array(out)


def auto(pr, k, hair, person, face, angle, curl, rng):
    H, W = pr.h, pr.w
    yv, xv = np.mgrid[0:H, 0:W]
    I = lambda *i: face[list(i)]
    near = lambda m, n: cv2.dilate(m.astype(np.uint8), ellipse_kernel(n)) > 0
    E = {}
    # —— 辅助线
    fw = np.linalg.norm(face[234] - face[454])
    R = .60 * fw
    cx, cy = face[[234, 454], 0].mean(), face[1, 1] - R * .93
    arc = lambda a, b, r=1.: np.c_[cx + R * r * np.cos(np.linspace(a, b, 160)), cy + R * r * np.sin(np.linspace(a, b, 160))]
    E["circle"] = [arc(np.pi * .62, np.pi * 2.1), arc(np.pi * 2.06, np.pi * 2.68, 1.006)]
    column = np.where(hair[:, int(np.clip(face[10, 0], 0, W - 1))] > 0)[0]
    top = min(column.min() if len(column) else face[10, 1], face[10, 1])
    E["vline"] = [smooth(np.vstack([[face[10, 0], top + 6], I(10, 151, 168, 5, 1, 0, 17, 152)]), 14)]
    across = (face[454] - face[234]) / fw
    for name, ids, half in (("h1", (33, 263), .56), ("h2", (98, 327), .50), ("h3", (61, 291), .43)):
        c = I(*ids).mean(0)
        c = c + across * ((cx - c[0]) * .8)
        E[name] = [bow(c - across * fw * half, c + across * fw * half, 7)]
    # —— 脸
    E["jawL"] = [smooth(face[OVAL[18:29]][::-1], 6)]
    E["jawR"] = [smooth(face[OVAL[8:19]], 6)]
    E["browL"] = [smooth(I(107, 66, 105, 63, 70), 3)[::-1], smooth(I(70, 46, 53, 52, 65, 55, 107), 3)]
    E["browR"] = [smooth(I(336, 296, 334, 293, 300), 3), smooth(I(300, 276, 283, 282, 295, 285, 336), 3)]
    E["eyeL"] = eye(face, (33, 246, 161, 160, 159, 158, 157, 173, 133), (33, 7, 163, 144, 145, 153, 154, 155, 133), 468,
                    (469, 470, 471, 472))
    E["eyeR"] = eye(face, (362, 398, 384, 385, 386, 387, 388, 466, 263), (362, 382, 381, 380, 374, 373, 390, 249, 263),
                    473, (474, 475, 476, 477))
    # 鼻梁只画背光侧
    lum = gauss(cv2.cvtColor(pr.photo, cv2.COLOR_BGR2GRAY).astype(float), 4)
    dark_left = sample(lum, I(50, 205)).mean() < sample(lum, I(280, 425)).mean()
    bridge = I(193, 122, 196, 236, 198) if dark_left else I(417, 351, 419, 456, 420)
    E["nose"] = [smooth(bridge, 5), smooth(I(129, 64, 98, 97, 2, 326, 327, 294, 358), 2)]
    E["lips"] = [smooth(I(61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291), 2),
                 smooth(I(78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308), 2),
                 smooth(I(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308), 2),
                 smooth(I(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291), 2)]
    # —— 头发
    eye_y = I(33, 263)[:, 1].mean()
    hair_area = int(hair.sum())
    q = outline(hair, person, np.array([cx, eye_y - .1 * fw]), eye_y + .15 * fw)
    if q is not None:
        m = len(q) // 2
        E["hairL"], E["hairR"] = [q[:m + 4]], [q[m - 4:]]
    if hair_area > 2000:
        cs = contours(k == FACE, 2, 3000)
        if cs:
            c = cs[0]
            ok = sample(near(hair > 0, 9), c) & (c[:, 1] < face[152, 1])
            parts = sorted(runs(c, ok, 30), key=len, reverse=True)[:3]
            E["fringe"] = [smooth(p, 5) for p in parts]
        skin_or_face = near(np.isin(k, (FACE,)), 9)
        side = []
        for c in contours(hair, 2, 2500)[:3]:
            ok = (c[:, 1] > eye_y + .10 * fw) & ~sample(skin_or_face, c) & (c[:, 1] < pr.crop - 14)
            side += runs(c, ok, 30)
        E["hair_sides"] = [smooth(p, 5) for p in sorted(side, key=len, reverse=True)[:4]]
    # —— 耳朵:脸部分区里超出脸部椭圆的那截
    oval = np.zeros((H, W), np.uint8)
    cv2.fillPoly(oval, [face[OVAL].astype(np.int32)], 1)
    ears = []
    for c in contours(k == FACE, 1.5, 3000)[:1]:
        band = (c[:, 1] > face[[105, 334], 1].min()) & (c[:, 1] < I(61, 291)[:, 1].max())
        ears = runs(c, band & ~sample(near(oval, 9), c) & ~sample(near(hair > 0, 5), c), 22)
    E["ears"] = [smooth(p, 3) for p in ears]
    # —— 眼镜和饰品
    eyes = cv2.convexHull(np.vstack([I(33, 133, 159, 145), I(263, 362, 386, 374)]).astype(np.int32))
    glass, jewel = [], []
    # 细镜框常被分割成断断续续的几截,先粘连再取轮廓
    joined = cv2.morphologyEx(cv2.dilate((k == ACCESSORY).astype(np.uint8), ellipse_kernel(3)), cv2.MORPH_CLOSE,
                              ellipse_kernel(9))
    n, comp = cv2.connectedComponents(joined)
    for i in range(1, n):
        m = comp == i
        if m.sum() < 40:
            continue
        c = np.argwhere(m).mean(0)[::-1]
        is_glass = m.sum() > 300 and abs(cv2.pointPolygonTest(eyes, (float(c[0]), float(c[1])), True)) < .25 * fw
        parts = [p for p in contours(m, .8, 20, cv2.RETR_CCOMP) if len(p) > 24]
        (glass if is_glass else jewel).extend(smooth(p, 2.5, True) for p in parts[:4])
    E["glasses"], E["jewelry"] = glass, jewel[:14]
    # —— 脖子、衣服、手
    ok_y = lambda c: (c[:, 1] < pr.crop - 14) & (c[:, 0] > 4) & (c[:, 0] < W - 6)
    neck = []
    for c in contours(k == SKIN, 2, 1500)[:3]:
        neck += runs(c, ok_y(c) & ~sample(near(np.isin(k, (FACE, HAIR, HAND)), 9), c), 25)
    E["neck"] = [smooth(p, 5) for p in sorted(neck, key=len, reverse=True)[:5]]
    clothes, skin_zone = [], near(np.isin(k, (SKIN, FACE, HAIR, HAND)), 9)
    for c in contours(np.isin(k, (CLOTH, LIGHT_CLOTH)), 2.5, 3000)[:4]:
        clothes += runs(c, ok_y(c) & ~sample(skin_zone, c), 40)
    for c in contours(k == LIGHT_CLOTH, 2.5, 3000)[:2]:
        clothes += runs(c, ok_y(c) & sample(near(k == CLOTH, 9), c), 40)
    E["clothes"] = [smooth(p, 7) for p in sorted(clothes, key=len, reverse=True)[:8]]
    hands = []
    for c in contours(k == HAND, 1., 1500)[:4]:
        hands += [smooth(p, 2.5) for p in runs(c, ok_y(c), 40)]
    hands.sort(key=lambda p: p[:, 0].mean())
    split = [p for p in hands if p[:, 0].mean() < cx], [p for p in hands if p[:, 0].mean() >= cx]
    E["handL"], E["handR"] = split
    E["folds"] = folds(pr, k, hair)
    E["strands"] = strands(pr, hair, angle, curl, rng) if hair_area > 2000 else []
    return E


def folds(pr, k, hair):
    """衣服里的主要结构线:翻领、领口、大褶。"""
    zone = cv2.erode(np.isin(k, (CLOTH, LIGHT_CLOTH)).astype(np.uint8), ellipse_kernel(17))
    g = cv2.createCLAHE(6., (5, 6)).apply(cv2.cvtColor(pr.photo, cv2.COLOR_BGR2GRAY))
    g = cv2.GaussianBlur(g, (0, 0), 2.6)
    e = cv2.Canny(g, 16, 40) * zone
    out = []
    n, comp, stats, _ = cv2.connectedComponentsWithStats((e > 0).astype(np.uint8), connectivity=8)
    for i in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:14] + 1:
        if stats[i, cv2.CC_STAT_AREA] < 70:
            break
        p = longest_path(comp == i)
        p = p[p[:, 1] < pr.crop - 14] if p is not None else None
        if p is not None and len(p) > 60 and np.hypot(*(p[-1] - p[0])) > .55 * length(p):
            out.append(smooth(p, 7))
    return out[:9]


def longest_path(m):
    """单像素宽的边缘 → 最长的一条折线(两次广度优先)。"""
    pts = {(int(x), int(y)) for y, x in np.argwhere(m)}

    def walk(s):
        prev, queue, last = {s: None}, [s], s
        for q in queue:
            last = q
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    r = (q[0] + dx, q[1] + dy)
                    if r in pts and r not in prev:
                        prev[r] = q
                        queue.append(r)
        return last, prev

    if not pts:
        return None
    a, _ = walk(next(iter(pts)))
    b, prev = walk(a)
    path = [b]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return np.array(path, float)


def strands(pr, hair, angle, curl, rng):
    """头发里的走向线:长发画长弧,卷发画短卷。"""
    core = cv2.erode(hair, ellipse_kernel(9))
    core[pr.crop - 20:] = 0
    ys, xs = np.where(core > 0)
    if len(ys) < 500:
        return []
    gap, steps, want = (30, 13, 26) if curl > .6 else (34, 46, 18)
    free, out = core.copy(), []
    for i in rng.permutation(len(ys))[:4000]:
        if len(out) >= want:
            break
        if not free[ys[i], xs[i]]:
            continue
        p = streamline(angle, core, (xs[i], ys[i]), steps)
        if len(p) < (9 if curl > .6 else 16):
            continue
        out.append(smooth(p, 4))
        cv2.polylines(free, [p.astype(np.int32)], False, 0, gap)
    return sorted(out, key=lambda p: (p[:, 0].mean() // 90, p[:, 1].mean()))


def collect(pr, k, hair, person, face, angle, curl, rng):
    E = auto(pr, k, hair, person, face, angle, curl, rng)
    for name, polys in pr.cfg["lines"].items():
        E[name] = [smooth(p, 3) for p in polys]
    for name in pr.cfg["skip_lines"]:
        E.pop(name, None)
    order = [n for n in ORDER if E.get(n)] + [n for n in E if n not in ORDER and E[n]]
    out = {}
    for n in order:
        polys = [np.asarray(p) for p in E[n] if len(p) > 7 and length(p) > 12]
        if polys:
            out[n] = polys
    return out
