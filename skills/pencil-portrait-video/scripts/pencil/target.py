"""第 2 步:先定成品。算出画布上每个像素最后该有多深(石墨密度)。"""
import cv2
import numpy as np

from .common import (ACCESSORY, BACKGROUND, CLOTH, FACE, FRAME_H, FRAME_W, HAIR, HAND, LIGHT_CLOTH, OVAL, SKIN,
                     Project, contours, ellipse_kernel, gauss, smooth, smoothstep)
from .detect import grid, labels

FEATURES = ((70, 63, 105, 66, 107, 133, 145, 33), (300, 293, 334, 296, 336, 362, 374, 263),
            (129, 1, 358, 327, 2, 98), (61, 40, 0, 270, 291, 405, 17, 181))


def inner_fill(a, mask, n):
    """贴边 n 像素用内侧的颜色替换,去掉背景透过来的亮边。"""
    core = cv2.erode(mask.astype(np.uint8), ellipse_kernel(2 * n - 1)).astype(float)
    w = gauss(core, 3)
    fill = np.where(w > .02, gauss(a * core, 3) / np.maximum(w, .02), a)
    return np.where(mask & (core == 0), fill, a)


def tensor(a, s):
    """结构张量:局部纹理方向和一致性。"""
    y, x = np.gradient(a)
    xx, yy, xy = gauss(x * x, s), gauss(y * y, s), gauss(x * y, s)
    return .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2, np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-7)


def hair_direction(pr, g, hair, face):
    """头发方向:沿头型走向打底,照片纹理和手画走向线优先。返回 (cos2θ, sin2θ, 卷曲度)。"""
    yv, xv = np.mgrid[0:pr.h, 0:pr.w].astype(float)
    cx, cy = face[[234, 454], 0].mean(), face[168, 1]
    base = np.arctan2(yv - cy, xv - cx) + np.pi / 2
    log = gauss(np.log(g + .05), .8)
    wide, c_wide = tensor(log, 14)
    m = .85 * smoothstep(.15, .5, c_wide)
    hx, hy = np.cos(2 * base) * (1 - m) + m * np.cos(2 * wide), np.sin(2 * base) * (1 - m) + m * np.sin(2 * wide)
    if pr.cfg["flow"]:
        fx, fy, fw = np.zeros_like(g), np.zeros_like(g), np.zeros_like(g) + 1e-9
        for q in pr.cfg["flow"]:
            p = smooth(q, 5)[::3]
            v = np.gradient(p, axis=0)
            for (x, y), t in zip(p, np.arctan2(v[:, 1], v[:, 0])):
                w = 1 / ((xv - x) ** 2 + (yv - y) ** 2 + 120) ** 2
                fx, fy, fw = fx + w * np.cos(2 * t), fy + w * np.sin(2 * t), fw + w
        near = smoothstep(1e-9, 4e-8, fw)
        hx, hy = hx * (1 - near) + near * fx / fw, hy * (1 - near) + near * fy / fw
    # 卷曲度:细方向和周围平均方向差得越多越卷
    fine, c_fine = tensor(log, 4)
    w = c_fine * hair
    mx, my = gauss(w * np.cos(2 * fine), 22), gauss(w * np.sin(2 * fine), 22)
    order = (np.hypot(mx, my) * hair).sum() / max((gauss(w, 22) * hair).sum(), 1e-6)
    curl = float(np.clip((.80 - order) / .35, 0, 1))
    if pr.tone("hair_curl") is not None:
        curl = float(pr.tone("hair_curl"))
    detail, c = tensor(log, 5 - 2 * curl)
    m = (.90 + .05 * curl) * smoothstep(.25 - .13 * curl, .6 - .18 * curl, c)
    if curl < .5:  # 直发里和大方向相反的纹理多半是反光,不跟
        m = m * (np.cos(2 * detail - np.arctan2(hy, hx)) > -.3)
    return hx * (1 - m) + m * np.cos(2 * detail), hy * (1 - m) + m * np.sin(2 * detail), curl


def lic(noise, c, s, n, step=1.5):
    """线积分卷积:让噪声沿方向场拉成丝。"""
    y0, x0 = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    out, total = noise.copy(), 1.
    for sign in (1, -1):
        x, y, px, py = x0.copy(), y0.copy(), c * sign, s * sign
        for i in range(n):
            x += px * step
            y += py * step
            a = cv2.remap(c, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            b = cv2.remap(s, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d = np.where(a * px + b * py < 0, -1, 1).astype(np.float32)
            px, py = a * d, b * d
            w = .5 + .5 * np.cos(np.pi * (i + 1) / (n + 1))
            out += w * cv2.remap(noise, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            total += w
    return out / total


def draw_strand(layer, p, alpha, width):
    """两头细、中间实的一根发丝,画在 2 倍分辨率的图层上。"""
    p = np.asarray(p) * 2
    x0, y0 = np.floor(p.min(0) - 8).astype(int).clip(0)
    x1, y1 = np.minimum(np.ceil(p.max(0) + 8).astype(int), [layer.shape[1], layer.shape[0]])
    if x1 <= x0 or y1 <= y0:
        return
    box, n, m = np.zeros((y1 - y0, x1 - x0), np.uint8), len(p), 14
    for z in range(m):
        a, b, t = int(z * (n - 1) / m), int((z + 1) * (n - 1) / m) + 1, z / m
        part = np.zeros_like(box)
        cv2.polylines(part, [np.round((p[a:b] - [x0, y0]) * 16).astype(np.int32)], False,
                      int(255 * alpha * np.sin(np.pi * min(1, .18 + t * .85)) ** 1.1),
                      max(1, int(round(2 * width * (1 - .6 * t)))), cv2.LINE_AA, 4)
        box = np.maximum(box, part)
    layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], box)


def skin_density(pr, b, median):
    """亮度 → 密度。浅肤色留白多;深肤色整体深,但亮部要拉得开,不能糊成一片。"""
    light = .012 + .88 * np.clip((.90 - b) / .80, 0, 1) ** 1.22
    deep = np.interp(b, [0, .05, .10, .16, .22, .30, .40, .55, .75, 1],
                     [.90, .84, .755, .655, .56, .45, .34, .225, .11, .03])
    w = pr.tone("skin")
    w = float(smoothstep(.26, .42, median)) if w is None else float(w)
    return light * w + deep * (1 - w), w


def build(root):
    pr = Project(root)
    rng = np.random.default_rng(pr.cfg["seed"] + 10)
    k, face, g0 = labels(pr)
    grid(pr)
    H, W = pr.h, pr.w
    yv, xv = np.mgrid[0:H, 0:W]
    cloth_all = np.isin(k, (CLOTH, LIGHT_CLOTH))

    # —— 去抠图亮边
    g8 = g0 * 255
    g8 = inner_fill(g8, k == HAND, 3)
    g8 = inner_fill(g8, k == SKIN, 3)
    g8 = inner_fill(g8, k == CLOTH, 4)
    g8 = g8.clip(0, 255).astype(np.uint8)
    g = g8 / 255.

    person = cv2.morphologyEx((k > 0).astype(np.uint8), cv2.MORPH_CLOSE, ellipse_kernel(5))
    person = (gauss(person.astype(float), 1.6) > .5).astype(np.uint8)
    hair = cv2.morphologyEx((k == HAIR).astype(np.uint8), cv2.MORPH_OPEN, ellipse_kernel(5))
    hair = (gauss(hair.astype(float), 2) > .5).astype(np.uint8)
    acc = gauss(cv2.dilate((k == ACCESSORY).astype(np.uint8), ellipse_kernel(3)).astype(float), 1.2)
    hand = gauss((k == HAND).astype(float), 1.1)

    # —— 五官掩膜:这里保留更多细节
    feat = np.zeros((H, W), np.uint8)
    for ids in FEATURES:
        cv2.fillConvexPoly(feat, cv2.convexHull(face[list(ids)].astype(np.int32)), 1)
    keep = gauss(cv2.dilate(feat, np.ones((13, 13))) * (k != HAIR).astype(float), 5)
    keep = np.maximum(keep, np.maximum(.6 * gauss((k == FACE).astype(float), 6), .75 * hand))

    # —— 皮肤
    s = g8.copy()
    for _ in range(4):
        s = cv2.bilateralFilter(s, 13, 18, 9)
    s, f = gauss(s / 255., 2.5), cv2.bilateralFilter(g8, 5, 12, 2) / 255.
    b = s * (1 - keep) + f * keep
    median = float(np.median(g[k == FACE])) if (k == FACE).any() else .6
    skin, light = skin_density(pr, b, median)
    detail = pr.tone("skin_detail")
    log = lambda n: np.log(gauss(f, n) + .06)
    lin_part = detail * (gauss(f, 4) - gauss(f, .6)) * keep + .3 * (gauss(f, 3) - gauss(f, .6)) * (1 - keep)
    log_part = .27 * detail * (log(5) - log(.6)).clip(-.8, .8) * keep
    skin = np.clip(skin + light * lin_part + (1 - light) * log_part, .0, .95)

    # —— 衣服、白衣服、饰品
    c = cv2.addWeighted(cv2.createCLAHE(1.6, (5, 7)).apply(g8), .6, g8, .4, 0)
    c2 = cv2.bilateralFilter(cv2.bilateralFilter(c, 9, 20, 5), 9, 20, 5)
    fine_c = gauss(c / 255., .6)
    cloth = np.clip(pr.tone("cloth_dark") - .95 * np.clip((gauss(c2 / 255., 1.) - .05) / .60, 0, 1)
                    - 1.5 * (fine_c - gauss(fine_c, 6)), .06, .92)
    gs = gauss(g, .8)
    white = np.clip(.012 + .62 * np.clip((.97 - gs) / .75, 0, 1) ** 1.05 + 1.6 * (gauss(gs, 4) - gs), 0, .8)
    lw = gauss((k == LIGHT_CLOTH).astype(float), 1.)
    cloth = cloth * (1 - lw) + white * lw
    metal = np.clip(1.0 - 1.15 * gauss(g, .5) - 1.2 * (gauss(g, .5) - gauss(g, 5)), .04, .94)
    cw = gauss(cloth_all.astype(float), 1.2)
    base = (skin * (1 - cw) + cloth * cw) * (1 - acc) + metal * acc

    # —— 笔触方向
    hx, hy, curl = hair_direction(pr, g, hair, face)
    slant = np.deg2rad(-46)
    hm = gauss(hair.astype(float), 1.5)
    ax = pr.up(np.cos(2 * slant) * (1 - hm) + hx * hm)
    ay = pr.up(np.sin(2 * slant) * (1 - hm) + hy * hm)
    angle = (.5 * np.arctan2(ay, ax)).astype(np.float32)
    ca, sa = np.cos(angle), np.sin(angle)
    noise = lambda s, n: (lambda a: (a - a.mean()) / a.std())(
        lic(gauss(rng.normal(size=(FRAME_H, FRAME_W)).astype(np.float32), s), ca, sa, n))
    fine, mid = noise(.55, int(36 - 21 * curl)), noise(1.4, int(46 - 28 * curl))
    clump, grain = noise(4.5, int(70 - 40 * curl)), noise(.8, 14)

    # —— 头发
    hc = cv2.createCLAHE(1.5, (4, 5)).apply(g8) / 255.
    shine = gauss(np.where(hair > 0, hc, 0), 3) / np.maximum(gauss(hair.astype(float), 3), .05)
    hair_lum = float(np.median(g[hair > 0])) if hair.any() else .1
    dark = pr.tone("hair_dark")
    dark = .93 - .30 * float(smoothstep(.28, .62, hair_lum)) if dark is None else dark
    li = np.clip((pr.up(shine) - .10) / .85, 0, 1)
    along = lic(pr.up(np.clip(gauss(hc, .55) - gauss(hc, 6), -.22, .22)), ca, sa, int(7 - 3 * curl))
    direct = pr.up((gauss(hc, .45) - gauss(hc, 5)).clip(-.26, .26))
    hair_t = (dark - pr.tone("hair_range") * li ** .95 + (.25 + li) * (.05 * mid + .05 * fine + .025 * clump)
              - (1.5 - .75 * curl) * along - (.35 + 1.2 * curl) * direct + .045 * fine + .04 * mid + .02 * clump)
    hair_t = np.clip(hair_t, .08, .94)
    dist = cv2.distanceTransform(hair, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - hair, cv2.DIST_L2, 5)
    dist = pr.up(gauss(dist.astype(float), 1.5)) * pr.scale
    edge = smoothstep(-4, 9, dist + 1.6 * mid + 1.2 * clump + fine)
    edge = .3 * edge + .7 * lic(edge.astype(np.float32), ca, sa, 22)
    hair_t = np.maximum(hair_t, .30 * np.exp(-(dist / 9.) ** 2) * (1 + .5 * mid).clip(0, 2))

    # —— 合到画布
    solid = ((k != HAIR) & (person > 0)).astype(np.uint8)
    inside = (cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5) < 10) & (cv2.distanceTransform(person, cv2.DIST_L2, 5) > 9)
    cover = pr.up(gauss(np.maximum(solid, inside).astype(float), 1.)).clip(0, 1)
    ccl, jj = pr.up(cw).clip(0, 1), pr.up(acc).clip(0, 1)
    t = pr.up(base) * cover
    t = np.clip(t * (1 + (.030 + .035 * light) * (1 - .4 * ccl) * (1 - jj) * grain) + .008 * grain * (1 - jj) * cover, 0, .95)
    ring = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, ellipse_kernel(3)).astype(float)
    outline = gauss(ring(person) * (1 - gauss(cv2.dilate(hair, ellipse_kernel(21)).astype(float), 3)), 1.1)
    t = np.maximum(t, pr.up(outline) * .52 * (1 - jj))
    t = np.maximum(t, pr.up(gauss(ring(cloth_all), 1.)) * .40 * (1 - smoothstep(-3, 3, dist)) * (1 - jj))
    t = np.maximum(t, pr.up(gauss(ring(k == HAND), 1.)) * .56)
    he = edge * (1 - jj)
    t = t * (1 - he) + hair_t * he

    # —— 下颌阴影,把脸和脖子分开
    jaw = pr.to_canvas(smooth(face[OVAL[11:26]], 4))
    under, stroke = np.zeros((FRAME_H, FRAME_W), np.float32), np.zeros((FRAME_H, FRAME_W), np.uint8)
    cv2.fillPoly(under, [np.vstack([jaw, jaw[::-1] + [0, 46]]).astype(np.int32)], 1.)
    cv2.polylines(stroke, [jaw[6:-4].astype(np.int32)], False, 1, 2, cv2.LINE_AA)
    k_jaw = .5 + .5 * light
    shadow = k_jaw * (.11 * gauss(under, (14, 8)) * gauss(under, 2) + .45 * gauss(stroke.astype(float), 2.6))
    t = t + shadow * (1 - ccl) * (1 - jj) * (1 - he) * cover

    # —— 碎发
    layer = np.zeros((FRAME_H * 2, FRAME_W * 2), np.uint8)
    for q in pr.cfg["locks"]:
        p0 = pr.to_canvas(smooth(q, 4))
        spread = np.linspace(0, 1, len(p0)) ** 1.5
        for _ in range(6):
            o = rng.normal(0, 5 - 2.5 * curl) + rng.normal(0, 14 - 8 * curl) * spread
            draw_strand(layer, p0 + np.c_[o, np.zeros(len(p0))], rng.uniform(.10, .34), 1.)
    outer = contours(hair, 0, 2000)
    if outer:
        c0, open_bg = outer[0], gauss((person == 0).astype(float), 8)
        centre = face[[234, 454]].mean(0)
        for q in c0[rng.choice(len(c0), int(60 - 34 * curl))]:
            if sample_at(open_bg, q) < .3 or q[1] > face[152, 1]:
                continue
            p = pr.to_canvas(q)
            out = (q - centre) / np.hypot(*(q - centre))
            a = angle[int(np.clip(p[1], 0, FRAME_H - 1)), int(np.clip(p[0], 0, FRAME_W - 1))]
            v = np.array([np.cos(a), np.sin(a)]) * rng.choice([-1, 1])
            tan = np.array([-out[1], out[0]])
            v = (tan if tan @ v > 0 else -tan) + rng.uniform(0, .16) * out
            turn = rng.choice([-1, 1]) * rng.uniform(.0, .02 + .10 * curl)
            pts, rot = [p - out * 3], np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            for _ in range(int(rng.uniform(14, 40))):
                v = rot @ v
                pts.append(pts[-1] + v / np.hypot(*v) * 2)
            draw_strand(layer, np.array(pts), rng.uniform(.10, .26), 1.)
    t = np.maximum(t, gauss(cv2.resize(layer, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA) / 255., .55) * 1.25)

    # —— 真实散发:背景干净时,比背景暗的细丝就是头发
    zone = gauss((cv2.dilate(hair, ellipse_kernel(61)) > 0).astype(float), 5) * (yv < face[152, 1])
    empty = (cv2.dilate((k > 0).astype(np.uint8), ellipse_kernel(19)) == 0)
    back = gauss(np.where(empty, g0, 0), 22) / np.maximum(gauss(empty.astype(float), 22), 1e-3)
    ring_bg = empty & (zone > .2)
    flat = float(np.std(g0[ring_bg] - back[ring_bg])) if ring_bg.sum() > 500 else 1.
    wisps = pr.tone("wisps")
    wisps = float(smoothstep(.035, .015, flat)) if wisps is None else float(wisps)
    free = gauss(np.isin(k, (BACKGROUND, HAIR)).astype(float), 1) > .8
    wisp = pr.up(smoothstep(.03, .21, back - gauss(g0, .7)) * zone * free * (gauss(empty.astype(float), 22) > .02)) * .82 * wisps

    # —— 四边用排线收掉
    Y, X = np.mgrid[0:FRAME_H, 0:FRAME_W]
    bottom = pr.oy + pr.crop * pr.scale
    side = lambda m: 55. if m.mean() > .06 else 12.
    fade = smoothstep(0, 1, (bottom - 14 - Y) / 150. + .13 * mid * (Y > bottom - 170))
    fade = fade * smoothstep(0, 1, (X - pr.ox - 3) / side(person[:pr.crop, :6]) + .10 * mid)
    fade = fade * smoothstep(0, 1, (pr.ox + W * pr.scale - 3 - X) / side(person[:pr.crop, -6:]) + .10 * mid)
    t = np.clip(np.maximum(t, wisp) * fade, 0, .94).astype(np.float32)

    pr.cache.mkdir(exist_ok=True)
    np.savez(pr.cache / "target.npz", density=t, hair=he.astype(np.float32), dist=dist.astype(np.float32), angle=angle,
             keep=pr.up(np.maximum(keep, np.maximum(acc, .7 * hand))).astype(np.float32))
    np.savez_compressed(pr.cache / "masks.npz", k=k, hair=hair, person=person, feat=feat, curl=curl, light=light)
    print(f"自动判断:肤色曲线 {light:.2f}(1 浅 0 深),卷曲度 {curl:.2f},散发 {wisps:.2f},头发深度 {dark:.2f}")
    from .render import still
    still(pr, t)


def sample_at(a, q):
    return a[int(np.clip(q[1], 0, a.shape[0] - 1)), int(np.clip(q[0], 0, a.shape[1] - 1))]
