"""第 3 步:把成品倒推成按时间排好的动作:描线、擦辅助线、铺调子、加深、提亮、精修。"""
import pickle

import cv2
import numpy as np

from .common import (ACCESSORY, CLOTH, FACE, HAND, LIGHT_CLOTH, SKIN, Project, gauss, gauss1d, length,
                     sample)
from .lines import GUIDES, NAMES_ZH, collect

LINES_BUDGET = 112.   # 线稿阶段最长秒数(tempo=1)
MAX_RATE = 760        # 每秒最多排多少笔
FINE = ("eye", "nos", "lip", "bro", "han", "ear", "gla", "jew")
# 排线用的分区
FEAT_, HAIR_, SKIN_, FACE_, CLOTH_, LIGHT_, ACC_, HAND_, NONE_ = range(9)


def human(p, a, rng):
    """手画的偏差:整条线轻微错位 + 缓慢弯曲 + 细小抖动。"""
    n = len(p)
    wave = lambda s: np.c_[gauss1d(rng.normal(size=n), s, mode="nearest"), gauss1d(rng.normal(size=n), s, mode="nearest")]
    return p + rng.normal(0, .5 * a, 2) + wave(22) * a * 5 + wave(4) * .45


def line_times(E, tempo):
    """每组线的红笔和铅笔用时,由线长决定。"""
    t = {}
    for name, polys in E.items():
        total = sum(length(p) for p in polys)
        red = .75 + .052 * np.sqrt(total) + .05 * len(polys)
        if name[:3] == "eye":
            red += .5
        t[name] = (red, red * 1.25)
    k = min(1., LINES_BUDGET / sum(a + b for a, b in t.values())) * tempo
    return {n: (a * k, b * k) for n, (a, b) in t.items()}


class Shader:
    """朝目标密度一笔一笔补。"""

    def __init__(self, pr, k, face, target, hair_soft, angle, feat, rng):
        self.pr, self.rng, self.angle = pr, rng, angle
        self.hair = hair_soft > .5
        # 头发里目标稍微模糊,免得把每根高光都抠出来
        soft = hair_soft * (gauss(target, 2.5) * .92 + .02) + (1 - hair_soft) * gauss(target, .8)
        self.target = np.clip(soft * 1.02, 0, .95)
        self.acc = np.zeros(target.shape, np.float32)
        reg = np.full(target.shape, NONE_)
        for src, dst in ((FACE, FACE_), (SKIN, SKIN_), (CLOTH, CLOTH_), (LIGHT_CLOTH, LIGHT_)):
            reg[k == src] = dst
        reg[self.hair] = HAIR_
        reg[(cv2.dilate(feat, np.ones((13, 13))) > 0) & (k == FACE) & ~self.hair] = FEAT_
        reg[k == HAND], reg[k == ACCESSORY] = HAND_, ACC_
        reg[pr.crop - 4:] = NONE_
        self.reg = reg

    def area(self, regs, box=None):
        return int(self._mask(regs, box).sum())

    def _mask(self, regs, box):
        m = np.isin(self.reg, regs)
        if box is not None:
            b = np.zeros_like(m)
            b[max(0, box[1]):box[3], max(0, box[0]):box[2]] = True
            m &= b
        return m

    def shade(self, regs, n, depth, floor, width, alpha, stroke, box=None, cell=64):
        """depth 是这一遍要达到目标的几成;返回按小块、来回顺序排好的笔画。"""
        rng, D, acc, angle, hair = self.rng, self.target, self.acc, self.angle, self.hair
        H, W = D.shape
        mask, out = self._mask(regs, box), []
        for _ in range(8):
            need = np.clip(D * depth - gauss(acc, 1.4), 0, None) * mask
            need[D < floor] = 0
            if need.max() < .02:
                break
            pr = (need ** 1.3).ravel()
            for q in rng.choice(H * W, max(1, n // 8), p=pr / pr.sum()):
                y, x = divmod(int(q), W)
                ln, jit = stroke * rng.uniform(.6, 1.35), rng.normal(0, .07)
                pts, in_hair = [(float(x), float(y))], hair[y, x]
                for sign in (0, np.pi):
                    px, py, last, half = float(x), float(y), angle[y, x] + sign, []
                    for _ in range(max(1, int(ln / 8))):
                        t = angle[int(py), int(px)]
                        t = t if np.cos(t - last) > 0 else t + np.pi
                        last = t
                        px, py = px + 4 * np.cos(t + jit), py + 4 * np.sin(t + jit)
                        xi, yi = int(px), int(py)
                        if not (0 <= xi < W and 0 <= yi < H):
                            break
                        if hair[yi, xi] != in_hair and rng.random() < .85:
                            break
                        if D[yi, xi] < .4 * D[y, x] and rng.random() < .6:
                            break
                        half.append((px, py))
                    pts = pts + half if sign == 0 else half[::-1] + pts
                if len(pts) < 2:
                    continue
                p = np.array(pts)
                a = alpha * rng.uniform(.6, 1.25) * (.5 + .6 * D[y, x])
                x0, y0 = np.floor(p.min(0) - 3).astype(int).clip(0)
                x1, y1 = np.ceil(p.max(0) + 4).astype(int)
                m = np.zeros((min(y1, H) - y0, min(x1, W) - x0), np.uint8)
                cv2.polylines(m, [np.round((p - [x0, y0]) * 16).astype(np.int32)], False, 255,
                              max(1, int(round(width))), cv2.LINE_AA, 4)
                A = acc[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                A += (1 - A) * (m / 255. * a * min(1, width / max(1, round(width))))
                out.append((p, width * rng.uniform(.8, 1.2), a))
        return self._order(out, cell, right_first=regs == [HAIR_])

    def _order(self, S, cell, right_first):
        """像真人那样一块一块排,块内顺着一个方向推。"""
        if not S:
            return []
        c = np.array([s[0].mean(0) for s in S])
        gx, gy = (c // cell).astype(int).T
        out = []
        for j in sorted(set(gx), reverse=right_first):
            for i in sorted(set(gy[gx == j]), reverse=j % 2 == 1):
                ix = np.where((gx == j) & (gy == i))[0]
                a = np.median(sample(self.angle, c[ix]))
                along = c[ix] @ np.array([-np.sin(a), np.cos(a)]) + self.rng.normal(0, 3, len(ix))
                out += list(ix[np.argsort(along)])
        return [(S[i][0] if j % 2 else S[i][0][::-1], *S[i][1:]) for j, i in enumerate(out)]


def box_of(p, pad):
    return [int(p[:, 0].min() - pad), int(p[:, 1].min() - pad), int(p[:, 0].max() + pad), int(p[:, 1].max() + pad)]


def shading(sh, face, k, curl, light, tempo):
    """排线分遍:先铺一层淡调子,再逐块加深。每项是 (名称, 秒, 参数)。"""
    B = lambda ids, p: box_of(face[list(ids)], p)
    eL, eR = B((33, 133, 159, 145), 14), B((263, 362, 386, 374), 14)
    bL, bR = B((70, 107, 63, 66), 8), B((300, 336, 293, 296), 8)
    nose, lips = B((129, 358, 1, 2), 3), B((61, 291, 0, 17), 3)
    chin = [int(face[172, 0]), int(face[2, 1]), int(face[397, 0]), int(face[152, 1]) + 6]
    both = [FEAT_, FACE_]
    cell = lambda big: 52 if curl > .6 else big
    long_, short_ = 60 - 36 * curl, 38 - 21 * curl
    # 名称, 权重秒, 分区, 覆盖倍数, depth, floor, width, alpha, 笔长, box, cell
    base = [
        ("左眼底", 1.6, [FEAT_], 1.0, .75, .30, 1.0, .38, 9, eL, 30),
        ("右眼底", 1.6, [FEAT_], 1.0, .75, .30, 1.0, .38, 9, eR, 30),
        ("左眉", .7, both, .8, .65, .20, 1.1, .27, 12, bL, 30),
        ("右眉", .7, both, .8, .65, .20, 1.1, .27, 12, bR, 30),
        ("鼻底", .7, [FEAT_], .4, .45, .30, 1.0, .30, 9, nose, 30),
        ("头发底", 7.0, [HAIR_], 1.6, .61, .12, 1.3, .29, long_, None, cell(80)),
        ("脸底", 4.4, both, .75, .62, .04, 1.4, .13, 46, None, 80),
        ("脖子底", 2.2, [SKIN_], .85, .60, .04, 1.5, .16, 52, None, 90),
        ("手底", 2.2, [HAND_], .65, .60, .03, 1.4, .13, 40, None, 80),
        ("衣服底", 4.2, [CLOTH_], .8, .55, .05, 1.6, .20, 60, None, 110),
    ]
    detail = [
        ("左眼", 1.6, [FEAT_], 1.5, 1.0, .20, .72, .40, 8, eL, 26),
        ("右眼", 1.6, [FEAT_], 1.5, 1.0, .20, .72, .40, 8, eR, 26),
        ("饰品", 2.6, [ACC_], 2.2, 1.02, .08, .85, .36, 9, None, 32),
        ("脸", 7.0, both, 1.6, .97, .05, 1.1, .21 - .05 * light, 26, None, 52),
        ("鼻", 1.3, [FEAT_], .45, .88, .12, 1.0, .20, 9, nose, 30),
        ("嘴", 1.5, [FEAT_], .5, .90, .12, .95, .20, 9, lips, 32),
        ("下巴", 1.6, both, .4, 1.0, .12, .95, .18, 9, chin, 44),
        ("脖子", 3.6, [SKIN_], 1.3, .97, .05, 1.2, .20, 36, None, 70),
        ("手", 7.0, [HAND_], 1.3, .97, .04, 1.0, .18, 20, None, 48),
        ("浅色衣服", 2.2, [LIGHT_], .8, .97, .03, 1.1, .16, 32, None, 60),
        ("衣服", 7.0, [CLOTH_], 1.3, .97, .06, 1.4, .30, 44, None, 90),
        ("头发", 11., [HAIR_], 2.0, 1.0, .10, .9, .34, short_, None, cell(68)),
    ]
    finish = [
        ("眼神", 1.7, [FEAT_], 1.0, 1.04, .20, .72, .42, 7, [eL[0], min(eL[1], eR[1]), eR[2], max(eL[3], eR[3])], 30),
        ("整体", 3.6, [FEAT_, FACE_, SKIN_, HAND_, CLOTH_, LIGHT_], .5, 1.0, .08, 1.1, .22, 24, None, 70),
        ("发丝", 4.4, [HAIR_], .8, 1.03, .15, .85, .37, short_ * .9, None, cell(66)),
    ]
    total = lambda s: sum(x[1] for x in s if sh.area(x[2], x[9]) > 60)
    scale = tempo * 68. / (total(base) + total(detail) + total(finish))

    def run(stage):
        for name, sec, regs, cover, depth, floor, width, alpha, stroke, box, size in stage:
            area = sh.area(regs, box)
            if area <= 60:
                continue
            sec *= scale
            n = int(min(cover * area / (stroke * width), MAX_RATE * sec))
            strokes = sh.shade(regs, max(40, n), depth, floor, width, alpha, stroke, box, size)
            if strokes:
                yield name, sec, strokes
    return run(base), run(detail), run(finish)


def lifts(face, target, sample_ok):
    """橡皮提亮的位置:额头、鼻梁、颧骨、下唇、下巴。"""
    m = lambda *w: sum(face[i] * v for i, v in w)
    cand = [[face[6], face[195], face[4]], [m((109, .5), (10, .5)), face[151], m((338, .5), (10, .5))],
            [face[84], face[17], face[314]], [face[118], face[50], face[205]], [face[347], face[280], face[425]],
            [face[148], m((152, .7), (17, .3)), face[377]]]
    out = []
    for c in cand:
        p = np.array(c)
        q = p.mean(0)
        p = q + (p - q) * .7
        if sample_ok(q):
            out.append(np.c_[np.interp(np.linspace(0, 2, 24), range(3), p[:, 0]),
                             np.interp(np.linspace(0, 2, 24), range(3), p[:, 1])])
    return out


def build(root):
    pr = Project(root)
    rng = np.random.default_rng(pr.cfg["seed"])
    T, M = pr.load("target.npz"), pr.load("masks.npz")
    face, k, hair = pr.load("detect.npz")["landmarks"], M["k"], M["hair"]
    target, hair_soft = pr.down(T["density"]), pr.down(T["hair"])
    angle = .5 * np.arctan2(pr.down(np.sin(2 * T["angle"])), pr.down(np.cos(2 * T["angle"])))
    curl, light, tempo = float(M["curl"]), float(M["light"]), pr.cfg["tempo"]

    E = collect(pr, k, hair, M["person"], face, angle, curl, rng)
    segs, now, chapters = [], 0., []
    chapters.append((0., "红笔标照片,铅笔画线稿"))
    for name, (red, pen) in line_times(E, tempo).items():
        a = .35 if name[:3] in FINE else .9
        segs.append(("red", now, now + red, name, [human(p, a * .6, rng) for p in E[name]]))
        segs.append(("line", now + red, now + red + pen, name, [human(p, a, rng) for p in E[name]]))
        now += red + pen
    chapters.append((now, "擦掉辅助线"))
    segs.append(("erase", now, now + 6 * max(.6, tempo), "", face[[234, 454, 10, 152]]))
    now = segs[-1][2]

    sh = Shader(pr, k, face, target, hair_soft, angle, M["feat"], rng)
    base, detail, finish = shading(sh, face, k, curl, light, tempo)
    count = 0
    for title, stage in (("铺一层淡调子", base), ("逐块加深", detail)):
        chapters.append((now, title))
        for name, sec, strokes in stage:
            segs.append(("shade", now, now + sec, name, strokes))
            now, count = now + sec, count + len(strokes)
    spots = lifts(face, target, lambda q: sample(k, q) == FACE)
    if spots:
        chapters.append((now, "橡皮提亮"))
        segs.append(("lift", now, now + 4.2 * max(.6, tempo), "", spots))
        now = segs[-1][2]
    chapters.append((now, "收紧暗部"))
    for name, sec, strokes in finish:
        segs.append(("shade", now, now + sec, name, strokes))
        now, count = now + sec, count + len(strokes)
    chapters.append((now, "精修:柔化轮廓、揉皮肤、理发丝、收五官"))

    with open(pr.cache / "plan.pkl", "wb") as f:
        pickle.dump(dict(segs=segs, guides=GUIDES, refine_at=now, chapters=chapters,
                         rows=smudge_rows(k, hair, pr), feats=feature_spots(face, k)), f)
    preview(pr, E, sh.acc)
    print("线稿:" + "、".join(f"{NAMES_ZH.get(n, n)}×{len(v)}" for n, v in E.items()))
    print(f"排线 {count} 笔,精修从 {now:.0f} 秒开始")


def smudge_rows(k, hair, pr):
    """揉擦路线:从上到下一行一行,每行横跨非头发部分。"""
    solid, out = (k > 0) & (hair == 0) & (k != ACCESSORY), []
    ys = np.where(solid.any(1))[0]
    for y in range(int(ys.min()) + 25, min(pr.crop - 40, int(ys.max())), 58):
        x = np.where(solid[y])[0]
        if len(x) > 40:
            out.append((y, int(x.min()) + 8, int(x.max()) - 8))
    return out


def feature_spots(face, k):
    """精修五官的来回路线 (x0, y0, x1, y1, 半高, 步数)。"""
    P = lambda a, b, ry, n: (*face[a], *face[b], ry, n)
    out = [P(33, 133, 18, 20), P(362, 263, 18, 20), P(70, 107, 12, 11), P(336, 300, 12, 11), P(129, 358, 16, 14),
           P(61, 291, 22, 22), P(172, 397, 24, 14)]
    cs = cv2.findContours(np.isin(k, (ACCESSORY, HAND)).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:4]:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) < 40:
            continue
        rows = max(1, min(4, round(h / 90)))
        for r in range(rows):
            yy = y + h * (r + .5) / rows
            out.append((x + 4, yy, x + w - 4, yy, float(np.clip(h / rows / 2, 10, 45)), 8 + int(w / 18)))
    return out


def preview(pr, E, acc):
    """线稿叠在照片上 + 排线结果,供检查。"""
    im = pr.photo.copy()
    for i, (name, polys) in enumerate(E.items()):
        for p in polys:
            cv2.polylines(im, [p.astype(int)], False, (0, 0, 255), 2, cv2.LINE_AA)
    right = cv2.cvtColor((255 - acc * 230).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(pr.root / "3_lines.png"), np.hstack([im, right]))
