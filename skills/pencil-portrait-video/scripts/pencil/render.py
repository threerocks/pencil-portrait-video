"""第 4 步:逐帧渲染。纸、照片、线条、排线、精修,加上一只手和它的影子。"""
import os
import pickle
import subprocess
import sys

import cv2
import numpy as np

from .common import FPS, FRAME_H, FRAME_W, Project, gauss
from .sprites import load

cv2.setNumThreads(2)
INK = np.array([33, 30, 30], np.float32)
RED, RED_ADD = np.array([.13, .10, .42], np.float32), np.array([16, 8, 70], np.float32)
yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)


def fps_round(t):
    return int(round(t * FPS))


class Canvas:
    """纸面 + 石墨图层。"""

    def __init__(self, pr):
        self.pr, rng = pr, np.random.default_rng(3)

        def noise(s):
            a = gauss(rng.normal(size=(FRAME_H, FRAME_W)).astype(np.float32), s)
            return (a - a.mean()) / a.std()

        # 顶光:上亮下暗
        lum = np.interp(np.arange(FRAME_H) / FRAME_H, [0, .08, .3, .5, .7, .85, .95, 1],
                        [219, 213, 193, 173, 158, 146, 133, 128]).astype(np.float32)[:, None]
        lum = lum * 1.045 * (1 + .035 * np.cos((xx / FRAME_W - .45) * 2.6) - .02)
        tooth = .62 * noise(.75) + .5 * noise(1.5) + .25 * noise(3)
        relief = np.roll(tooth, 1, 0) - np.roll(tooth, -1, 0)
        relief /= relief.std()
        waves = noise(70) * .012 + noise((40, 60)) * .005
        blank = (lum * (1 + (.006 + .009 * np.clip((lum - 130) / 85, 0, 1)) * relief + waves))[..., None]
        blank = blank * np.array([1.012, 1., .99], np.float32)
        light = (lum / 200)[..., None]
        self.grain = np.clip(1 + .24 * noise(.7) + .13 * noise(1.3), .3, 1.5).astype(np.float32)
        self.line_grain = np.clip(1 + .17 * noise(1.1) + .10 * noise(9), .45, 1.3).astype(np.float32)
        # 贴上参考照片
        ph = pr.photo[:pr.crop].astype(np.float32)
        ph = cv2.resize(ph, None, fx=pr.ref_scale, fy=pr.ref_scale, interpolation=cv2.INTER_AREA)
        self.ph, self.pw = ph.shape[:2]
        grey = ph.mean(2, keepdims=True)
        ph = (grey + (ph - grey) * .86) * .80 + 34
        x0, y0 = pr.ref_x, pr.ref_y
        shadow = np.zeros((FRAME_H, FRAME_W), np.float32)
        shadow[y0:y0 + self.ph + 5, x0 - 1:x0 + self.pw + 3] = 1
        paper = blank * (1 - .38 * gauss(shadow, 3.5))[..., None]
        border = np.s_[y0 - 5:y0 + self.ph + 5, x0 - 5:x0 + self.pw + 5]
        paper[border] = blank[border] * 1.04
        at = np.s_[y0:y0 + self.ph, x0:x0 + self.pw]
        paper[at] = ph * light[at] * (1 + .012 * relief[at])[..., None] * 1.02
        self.paper, self.light = paper.astype(np.float32), light.astype(np.float32)
        self.ink = {n: np.zeros((FRAME_H, FRAME_W), np.float32) for n in ("guide", "keep", "red")}

    def deposit(self, layer, p, width, alpha, grain=None, mode="add"):
        p = np.asarray(p)
        m = int(width + 4)
        x0, y0 = np.floor(p.min(0) - m).astype(int).clip(0)
        x1, y1 = np.minimum(np.ceil(p.max(0) + m).astype(int), [FRAME_W, FRAME_H])
        if x1 <= x0 or y1 <= y0:
            return
        t = max(1, int(np.ceil(width - .25)))
        b = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(b, [np.round((p - [x0, y0]) * 16).astype(np.int32)], False, 255, t, cv2.LINE_AA, 4)
        s = np.s_[y0:y1, x0:x1]
        c = b * (alpha * min(1, width / t) / 255.)
        if grain is not None:
            c = c * grain[s]
        c, a = np.clip(c, 0, 1), self.ink[layer]
        if mode == "max":
            a[s] = np.maximum(a[s], c)
        elif mode == "add":
            a[s] += (1 - a[s]) * c
        else:
            a[s] *= 1 - c

    def compose(self):
        k = self.ink["keep"]
        halo = cv2.GaussianBlur(cv2.resize(k, (FRAME_W // 2, FRAME_H // 2), interpolation=cv2.INTER_AREA), (0, 0), 1.8)
        d = 1 - (1 - .84 * k) * (1 - .20 * cv2.resize(halo, (FRAME_W, FRAME_H))) * (1 - self.ink["guide"])
        d = np.clip(d, 0, .96)[..., None]
        f = self.paper * (1 - d) + INK * (d * (.55 + .45 * self.light))
        r = (self.ink["red"] * .86)[..., None]
        return f * (1 - r) + (self.paper * RED + RED_ADD) * r


class Film:
    """逐帧计划:frames[i] = (这一帧的动作, 手的姿态)。"""

    def __init__(self, pr):
        self.pr, self.cv = pr, Canvas(pr)
        with open(pr.cache / "plan.pkl", "rb") as f:
            self.plan = pickle.load(f)
        z = pr.load("target.npz")
        self.target, self.dist, self.angle = z["density"], z["dist"], z["angle"]
        hair = np.clip(z["hair"], 0, 1) * (self.dist > -14)
        self.weight = dict(
            line=np.ones_like(self.target), feat=np.ones_like(self.target),
            skin=((1 - np.clip(hair * 1.2, 0, 1)) * (1 - .75 * np.clip(z["keep"], 0, 1))).astype(np.float32),
            hair=np.clip(cv2.GaussianBlur((self.dist > -22).astype(np.float32), (0, 0), 5), 0, 1))
        self.jitter = np.random.default_rng(5)
        self.frames = [([], None) for _ in range(fps_round(self.plan["refine_at"]))]
        for i, seg in enumerate(self.plan["segs"]):
            getattr(self, "_shade" if seg[0] == "shade" else "_erase" if seg[0] == "erase" else "_trace")(i, seg)
        self._refine()
        self.draw_end = len(self.frames)
        self.frames += [([], None)] * fps_round(pr.cfg["hold"])
        self.n = len(self.frames)

    # —— 握笔姿势:每段换一点角度和笔长
    def _pose(self, seg, i, ctr):
        j, (x, y) = np.random.default_rng(100 + i).uniform(-5, 5), ctr
        if seg[0] == "red":
            return "rA", (90, 150, 60)[i % 3], (-4 if y < 430 else 14) + j
        if seg[0] == "lift":
            return "kA", 0, 40 + j
        if seg[3][:3] in ("eye", "nos", "lip", "bro", "ear", "gla", "jew") or (
                seg[0] == "shade" and np.ptp([s[0][0][0] for s in seg[4]]) < 150):
            return "pC", (60, 130, 90)[i % 3], 56 + j
        if x > 700:
            return "pB", (250, 330, 190)[i % 3], (30 if y > 1000 else 14) + j
        if y < 1180 and i % 2:
            return "pB", (250, 300, 200)[i % 3], 17 + j
        return "pC", (250, 330, 200)[i % 3], 62 + j

    def _trace(self, i, seg):
        """描线:弯处慢、直处快,线与线之间抬笔。"""
        kind, t0, t1, name, data = seg
        pr, a, b = self.pr, fps_round(t0), min(len(self.frames), fps_round(t1))
        if kind == "red":
            f, inside = pr.to_ref, lambda p: (p[:, 1] < pr.crop - 6) & (p[:, 0] < pr.w - 8) & (p[:, 0] > 4) & (p[:, 1] > 2)
        else:
            f, inside = pr.to_canvas, lambda p: p[:, 1] < pr.crop - 14
        ps = [f(p[inside(p)]) for p in data if inside(p).sum() > 7] or [f(data[0])]
        size = np.array([max(40, np.hypot(*np.diff(p, axis=0).T).sum()) for p in ps]) ** .75
        gap, lead = (0 if len(ps) == 1 else 2 if len(ps) > 20 else 3), 4
        room = max(len(ps) * 3, b - a - lead - 3 - gap * (len(ps) - 1))
        dur = np.maximum(2, np.floor(size / size.sum() * room)).astype(int)
        ctr = np.vstack(ps).mean(0)
        tool, ext, deg = self._pose(seg, i, ctr)
        fr = a + lead
        seq = [(q, ps[0][0], None) for q in range(a, fr)]
        for z, (p, d) in enumerate(zip(ps, dur)):
            turn = np.abs(np.gradient(np.unwrap(np.arctan2(*np.gradient(p, axis=0).T[::-1]))))
            speed = 1 / (1 + 6 * np.convolve(turn, np.ones(9) / 9, "same"))
            wobble = np.interp(np.arange(len(p)), np.linspace(0, len(p), 8), self.jitter.normal(size=8))
            cu = np.cumsum(speed * (1 + .25 * wobble).clip(.4, 2))
            cu, e0 = (cu - cu[0]) / (cu[-1] - cu[0]), 0
            for q in range(d):
                x = (q + 1) / d
                x = .8 * x + .2 * x * x * (3 - 2 * x)
                e = int(np.searchsorted(cu, x - 1e-9))
                e = min(len(p) - 1, max(e0 + 1, e))
                seq.append((fr + q, p[e], (z, e0, e)))
                e0 = e
            fr += d
            if z < len(ps) - 1:
                seq += [(fr + q, p[-1] + (ps[z + 1][0] - p[-1]) * (q + 1) / (gap + 1), None) for q in range(gap)]
                fr += gap
        while fr < b:
            seq.append((fr, ps[-1][-1] + np.array([1.2, .8]) * min(12, fr - seq[-1][0] + 1), None))
            fr += 1
        prev, press = None, np.random.default_rng(i).normal(size=40)
        for q, pt, op in seq:
            late = q >= b
            q = min(q, b - 1)
            if op:
                p = ps[op[0]][op[1]:op[2] + 1]
                self.frames[q][0].append((kind, name, p, 1. if late else float(.92 + .13 * press[q % 40] * .6)))
            if late:
                continue
            blur = None if prev is None else (pt - prev) * .55
            lean = float(np.clip((pt[0] - ctr[0]) * .02, -7, 7))
            self.frames[q] = (self.frames[q][0], (tool, ext, pt + self.jitter.normal(0, .25, 2), deg + lean, blur))
            prev = pt

    def _shade(self, i, seg):
        """排线:一帧落几十笔,手沿笔画方向来回摆。"""
        _, t0, t1, _, data = seg
        a, b = fps_round(t0), min(len(self.frames), fps_round(t1))
        n = b - a
        ctr = self.pr.to_canvas(np.vstack([s[0].mean(0) for s in data])).mean(0)
        tool, ext, deg = self._pose(seg, i, ctr)
        now, hand, e0 = deg, None, 0
        for q in range(n):
            e = int(round((q + 1) / n * len(data)))
            part = data[e0:e]
            self.frames[a + q][0].extend(("shade", "", s[0], s[1], s[2]) for s in part)
            s = self.pr.to_canvas((part[len(part) // 2] if part else data[min(e0, len(data) - 1)])[0])
            v = s[-1] - s[0]
            ll = np.hypot(*v) + 1e-6
            swing = .5 * np.sin((a + q) * 2.33)
            pt = s.mean(0) + v * swing * (1. if ll < 45 else 1.75)
            hand = pt if hand is None else hand + (pt - hand) * .9
            now += (deg + np.clip((hand[0] - ctr[0]) * .04, -13, 13) - now) * .16
            blur = v / ll * min(ll * .8, 64) * abs(np.cos((a + q) * 2.33))
            self.frames[a + q] = (self.frames[a + q][0], (tool, ext, hand.copy(), now, blur))
            e0 = e

    def _erase(self, i, seg):
        """手指擦掉辅助线。"""
        _, t0, t1, _, f = seg
        a, b = fps_round(t0), min(len(self.frames), fps_round(t1))
        f = self.pr.to_canvas(f)
        cx, top, bot, half = f[:2, 0].mean(), f[2, 1], f[3, 1], (f[1, 0] - f[0, 0]) / 2
        u = np.linspace(0, 1, 8)
        px = cx + half * np.array([.5, .95, .75, .1, -.3, 0, .4, .8])
        py = top + (bot - top) * np.array([1., .8, .5, .75, .9, .4, .15, .3])
        for q in range(b - a):
            t, w = q / (b - a), np.sin((a + q) * 2.1)
            pt = np.array([np.interp(t, u, px) + w * 46, np.interp(t, u, py) - w * 30])
            self.frames[a + q][0].append(("erase", "", pt, t))
            self.frames[a + q] = (self.frames[a + q][0], ("eA", 0, pt, 66 + float((pt[0] - 560) * .02),
                                                         np.array([46, -30]) * abs(np.cos((a + q) * 2.1)) * 1.1))

    def _refine(self):
        """精修:轮廓 → 皮肤 → 头发 → 五官,全程由手里的工具带着变化。"""
        pr, F = self.pr, self.frames
        tempo = pr.cfg["tempo"]
        strong = lambda v: 1 - (1 - v) ** (1 / tempo)
        frames = lambda v: max(8, int(v * tempo))
        pt = np.array([540., 900.])

        def go(p1, n, tool, deg):
            nonlocal pt
            p0 = pt
            for q in range(n):
                t = (q + 1) / n
                t = t * t * (3 - 2 * t)
                pt = p0 + (p1 - p0) * t
                F.append(([], (*tool, pt, deg, (p1 - p0) / n * .6)))

        # 1 橡皮沿头型擦软外轮廓
        edges = [np.vstack(s[4]) for s in self.plan["segs"] if s[0] == "line" and s[3] in ("hairL", "hairR")]
        if edges:
            e = pr.to_canvas(np.vstack(edges))
            c, n = np.r_[0, np.cumsum(np.hypot(*np.diff(e, axis=0).T))], frames(125)
            prev = pt = e[0]
            for q in range(n):
                u = int(np.interp((q + 1) / n * c[-1], c, np.arange(len(e))))
                p, nx = e[u], e[min(len(e) - 1, u + 12)] - e[max(0, u - 12)]
                nx = nx / (np.hypot(*nx) + 1e-6)
                pt = p + nx * np.sin(q * 2.2) * 26
                F.append(([("mix", "line", np.array([prev, p]), 30, strong(.62))],
                          ("kA", 0, pt, 40 + (p[0] - 540) * .035, nx * 24 * abs(np.cos(q * 2.2)))))
                prev = p
        # 2 擦笔一行一行揉皮肤和衣服
        way = []
        for j, (y, a, b) in enumerate(self.plan["rows"]):
            a, b = pr.to_canvas((a, y)), pr.to_canvas((b, y))
            way += [a + [0, 14], b - [0, 14]] if j % 2 == 0 else [b - [0, 14], a + [0, 14]]
        way = np.array(way)
        c = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
        go(way[0], 7, ("kA", 0), 42)
        n, prev = frames(300), way[0]
        for q in range(n):
            d = (q + 1) / n * c[-1]
            p = np.array([np.interp(d, c, way[:, 0]), np.interp(d, c, way[:, 1])])
            o = np.array([np.cos(q * 1.15) * 30, np.sin(q * 1.15) * 22])
            pt = p + o
            ops = [("mix", "skin", np.array([prev, p]), 88, strong(.30))]
            if q > n * .66:
                ops.append(("all", "skin", strong(.03)))
            F.append((ops, ("kA", 0, pt, 42 + (p[0] - 520) * .03, o[::-1] * np.array([-.9, .9]))))
            prev = p
        # 3 细铅笔一缕一缕理头发
        left = (self.dist > -8).astype(np.float32)
        n = frames(320) if left.mean() > .01 else 0
        end, tool = len(F) + n, ("pC", 260)
        cols = np.where(left.any(0))[0]
        lo, hi = (cols.min(), cols.max()) if len(cols) else (0, FRAME_W)
        while len(F) < end - 4:
            k = 1 - (end - len(F)) / n
            blur = cv2.GaussianBlur(left, (0, 0), 16)
            zone = np.where(np.abs(xx - (lo + (hi - lo) * ((k * 2) % 1))) < 170, 1, .45)
            sub = (blur * zone)[::6, ::6]
            y, x = np.unravel_index(np.argmax(sub), sub.shape)
            path = self._hair_path(np.array([x, y], float) * 6)
            go(path[0], 2, tool, 60 + (path[0][0] - 540) * .03)
            for q in range(4):
                a, b = int(q / 4 * (len(path) - 1)), int((q + 1) / 4 * (len(path) - 1))
                pt = path[b]
                ops = [("mix", "hair", path[a:b + 1], 27, .8)] + ([("all", "hair", strong(.03))] if k > .55 else [])
                F.append((ops, (*tool, pt, 60 + (pt[0] - 540) * .03, (path[b] - path[a]) * .6)))
            m = np.zeros((FRAME_H, FRAME_W), np.uint8)
            cv2.polylines(m, [path.astype(np.int32)], False, 255, 44, cv2.LINE_AA)
            left *= 1 - m / 255. * .9
        # 4 五官、饰品收拾细节
        for x0, y0, x1, y1, ry, steps in self.plan["feats"]:
            if min(y0, y1) > pr.crop - 20:
                continue
            a, b, steps = pr.to_canvas((x0, y0)), pr.to_canvas((x1, y1)), max(5, int(steps * tempo))
            go(a, 5, ("pC", 130), 58)
            prev = a
            for q in range(steps):
                p = a + (b - a) * (q + 1) / steps
                o = np.array([np.cos(q * 2.1) * 9, np.sin(q * 2.1) * ry * .6])
                pt = p + o
                F.append(([("mix", "feat", np.array([prev, p]), max(ry, 20) + 22, strong(.42)), ("all", "line", .02)],
                          ("pC", 130, pt, 58 + (pt[0] - 500) * .02, o * .5)))
                prev = p
        for q in range(16):  # 手离开画面
            t = (q + 1) / 16
            F.append(([("all", "line", .18)], ("pC", 130, pt + np.array([900, 900]) * t ** 2, 58, np.array([60, 60]) * t)))

    def _hair_path(self, p):
        out = [p]
        for sign in (0, np.pi):
            v, c, half = self._at(self.angle, p) + sign, p.copy(), []
            for _ in range(30):
                t = self._at(self.angle, c)
                t = t if np.cos(t - v) > 0 else t + np.pi
                v, c = t, c + 3.2 * np.array([np.cos(t), np.sin(t)])
                if self._at(self.dist, c) < -6:
                    break
                half.append(c.copy())
            out = out + half if sign == 0 else half[::-1] + out
        out = np.array(out) if len(out) > 2 else np.array([p, p + 4, p + 8])
        return out[::-1] if out[0, 1] > out[-1, 1] else out

    @staticmethod
    def _at(a, p):
        return a[int(np.clip(p[1], 0, FRAME_H - 1)), int(np.clip(p[0], 0, FRAME_W - 1))]

    # —— 执行动作
    def apply(self, op):
        cv, ink, kind = self.cv, self.cv.ink, op[0]
        if kind == "red":
            cv.deposit("red", op[2], 2.2, .9 * op[3], mode="max")
        elif kind == "line":
            guide = op[1] in self.plan["guides"]
            a = .80 if guide else {"brow": .66, "nose": .82, "fold": .55, "stra": .72}.get(op[1][:4], .90)
            cv.deposit("guide" if guide else "keep", op[2], 1.9 if guide else 2.1, a * op[3], cv.line_grain, "max")
        elif kind == "shade":
            cv.deposit("keep", self.pr.to_canvas(op[2]), op[3] * self.pr.scale, op[4], cv.grain)
        elif kind == "lift":
            cv.deposit("keep", op[2], 12, self.pr.tone("lift"), mode="erase")
        elif kind == "mix":
            p, r, a = op[2], op[3], op[4]
            x0, y0 = np.floor(p.min(0) - r * 1.6).astype(int).clip(0)
            x1, y1 = np.minimum(np.ceil(p.max(0) + r * 1.6).astype(int), [FRAME_W, FRAME_H])
            if x1 <= x0 or y1 <= y0:
                return
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.polylines(m, [np.round((p - [x0, y0]) * 16).astype(np.int32)], False, 255, max(1, int(r * 1.25)),
                          cv2.LINE_AA, 4)
            s = np.s_[y0:y1, x0:x1]
            w = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), r * .24) * a * self.weight[op[1]][s]
            ink["keep"][s] += (self.target[s] - ink["keep"][s]) * w
            ink["guide"][s] *= 1 - w
        elif kind == "all":
            w = self.weight[op[1]] * op[2]
            ink["keep"] += (self.target - ink["keep"]) * w
            ink["guide"] *= 1 - w
        elif kind == "erase":
            p, r = op[2], 135
            x, y = int(p[0]), int(p[1])
            s = np.s_[max(y - r, 0):min(y + r, FRAME_H), max(x - r, 0):min(x + r, FRAME_W)]
            m = np.clip(1.25 - np.hypot(xx[s] - p[0], yy[s] - p[1] - 10) / r * 1.25, 0, 1)
            ink["guide"][s] *= 1 - .24 * m
            if op[3] > .86:
                ink["guide"] *= .84

    def _hand(self, f, name, ext, pos, deg, blur):
        """影子落向正下方,离笔尖越远越虚;快速移动时加运动模糊。"""
        o, org = load(name, ext)
        q, size, al = .25, (FRAME_W // 4, FRAME_H // 4), o[..., 3]
        c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
        m = np.float32([[c - .36, -s, 0], [s + .30, c, 0]])
        m[:, 2] = np.array(pos) - m[:, :2] @ np.array(org, float)
        shade = lambda: cv2.warpAffine(al, m * q, size).astype(np.float32) / 255
        S = shade()
        near = np.clip(1 - np.hypot(xx[::4, ::4] - pos[0], yy[::4, ::4] - pos[1]) / 800, 0, 1)
        s1, s2 = cv2.GaussianBlur(S, (0, 0), 2.2), cv2.GaussianBlur(S, (0, 0), 11)
        big = np.zeros_like(S)
        for dy, a in ((170, 1.), (420, .85), (380, .7)):
            m[1, 2] += dy
            big = np.maximum(big, a * shade())
        big = cv2.GaussianBlur(big, (0, 0), 36)
        k = (1 - .60 * (s1 * near + s2 * (1 - near))) * (1 - (.44 if name == "rA" else .24) * big)
        f *= cv2.resize(k, (FRAME_W, FRAME_H))[..., None]

        def warp(p):
            t = np.float32([[c, -s, p[0] - c * org[0] + s * org[1]], [s, c, p[1] - s * org[0] - c * org[1]]])
            return cv2.warpAffine(o, t, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR).astype(np.float32)

        if blur is not None and np.hypot(*blur) > 3:
            n = int(np.clip(np.hypot(*blur) / 3, 3, 14))
            w = sum(warp(np.asarray(pos) + np.asarray(blur) * t) for t in np.linspace(-.5, .5, n)) / n
        else:
            w = warp(pos)
        f *= 1 - w[..., 3:] / 255
        f += w[..., :3] * np.clip(self.cv.light * 1.12 + .06, .7, 1.12)

    def image(self, i, hand=None):
        f = self.cv.compose()
        if hand:
            self._hand(f, *hand)
        r = np.random.default_rng(i)
        f *= 1 + .004 * np.sin(i * .11) - (.012 if hand else 0)
        f += cv2.resize(r.normal(0, 2., (FRAME_H // 2, FRAME_W // 2, 1)).astype(np.float32),
                        (FRAME_W, FRAME_H))[..., None]
        return cv2.GaussianBlur(f.astype(np.float32), (0, 0), .62).clip(0, 255).astype(np.uint8)

    def play(self, wanted, sink):
        """从头推进到最后一个需要的帧,把需要的帧交给 sink。"""
        wanted = set(wanted)
        for i in range(max(wanted) + 1):
            for op in self.frames[i][0]:
                self.apply(op)
            if i in wanted:
                sink(i, self.image(i, self.frames[i][1]))


def still(pr, density):
    """只看成品:不经过绘制过程,直接把目标密度印在纸上。"""
    cv = Canvas(pr)
    cv.ink["keep"][:] = density
    f = cv2.GaussianBlur(cv.compose().astype(np.float32), (0, 0), .62).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(pr.root / "2_final.png"), f)
    face = pr.to_canvas(pr.load("detect.npz")["landmarks"][[10, 152, 234, 454]])
    c, h = face.mean(0), np.ptp(face[:, 1])
    x0, y0 = max(0, int(c[0] - h)), max(0, int(c[1] - 1.15 * h))
    part = f[y0:int(c[1] + .85 * h), x0:int(c[0] + h)]
    cv2.imwrite(str(pr.root / "2_face.png"), cv2.resize(part, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC))


def workers():
    """并行进程数:留两个核给系统,每个进程约 1.5 GB 内存。"""
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (AttributeError, ValueError, OSError):
        mem = 16
    return int(max(1, min(8, (os.cpu_count() or 4) - 2, mem // 3)))


def run_parallel(args_list):
    cli = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pencil_video.py")
    ps = [subprocess.Popen([sys.executable, cli, *map(str, a)]) for a in args_list]
    if any([p.wait() for p in ps]):
        raise SystemExit("有渲染进程失败,看上面的报错")


def split_even(n, k):
    """均分帧数。每段都从头重放笔画,但重放一帧不到出图的百分之一,可以忽略。"""
    return [n * i // k for i in range(k + 1)]


def sheet(root):
    """抽 21 帧拼成一张过程总览。"""
    pr = Project(root)
    film = Film(pr)
    end = film.draw_end
    ids = sorted({int(end * v) for v in np.linspace(.04, .985, 20)} | {film.n - 1})
    d = pr.cache / "sheet"
    d.mkdir(exist_ok=True)
    for p in d.glob("*.png"):
        p.unlink()
    k = min(workers(), 7)
    run_parallel([["_stills", root, d, *ids[i::k]] for i in range(k)])
    ims = [cv2.imread(str(d / f"{i:06d}.png")) for i in ids]
    ims = [cv2.putText(cv2.resize(a, (300, 533), interpolation=cv2.INTER_AREA), f"{i / FPS:.0f}s", (8, 524), 0, .6,
                       (255, 255, 255), 2) for a, i in zip(ims, ids)]
    while len(ims) % 7:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(pr.root / "3_process.png"), np.vstack([np.hstack(ims[i:i + 7]) for i in range(0, len(ims), 7)]))
    print(f"全片 {film.n / FPS:.0f} 秒,画完在 {end / FPS:.0f} 秒")


def stills(root, out, ids):
    ids = [int(i) for i in ids]
    Film(Project(root)).play(ids, lambda i, f: cv2.imwrite(os.path.join(out, f"{i:06d}.png"), f))


def segment(root, a, b, out):
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FRAME_W}x{FRAME_H}", "-r",
         str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
         "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-threads", "3", "-crf", "18",
         "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    Film(Project(root)).play(range(a, b), lambda i, f: p.stdin.write(f.tobytes()))
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg 编码失败")


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout)


def video(root):
    pr = Project(root)
    film = Film(pr)
    d = pr.cache / "segments"
    d.mkdir(exist_ok=True)
    for p in d.iterdir():
        p.unlink()
    k = workers()
    cuts = split_even(film.n, k)
    jobs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    print(f"渲染 {film.n} 帧({film.n / FPS:.0f} 秒),{len(jobs)} 个进程并行 …")
    run_parallel([["_segment", root, a, b, d / f"{i}.mp4"] for i, (a, b) in enumerate(jobs)])
    (d / "list.txt").write_text("".join(f"file '{i}.mp4'\n" for i in range(len(jobs))))
    out, silent = pr.root / "video.mp4", d / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(d / "list.txt"), "-c", "copy",
                    "-movflags", "+faststart", str(silent)], check=True)
    music = pr.cfg["music"]
    if music:
        add_music(silent, (pr.root / music).resolve(), out)
    else:
        silent.replace(out)
    for p in d.glob("*.mp4"):
        p.unlink()
    from .check import check
    check(root)


def add_music(silent, music, out):
    """配乐不够长就交叉淡化接上,头尾淡入淡出。"""
    if not music.exists():
        raise SystemExit(f"找不到配乐 {music}")
    D, M = duration(silent), duration(music)
    fade = min(5., M / 4)
    copies = max(1, int(np.ceil((D - fade) / (M - fade))))
    args, chain, last = [], "", "[1:a]"
    for i in range(copies):
        args += ["-i", str(music)]
        if i:
            chain += f"{last}[{i + 1}:a]acrossfade=d={fade}:c1=qsin:c2=qsin[m{i}];"
            last = f"[m{i}]"
    chain += (f"{last}atrim=0:{D},afade=t=in:d=0.6,afade=t=out:st={D - 3.5}:d=3.5,"
              "loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent), *args, "-filter_complex", chain, "-map", "0:v",
                    "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t",
                    f"{D}", str(out)], check=True)
