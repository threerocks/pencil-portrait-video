"""第 1 步:裁图、认脸、分区,写出 project.json。"""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .common import (CLOTH, FACE_HEIGHT, FRAME_W, HAIR, LABELS, LIGHT_CLOTH, MAX_H,
                     MAX_W, SCALE, Project, ellipse_kernel, gauss, polygon_mask)

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "face_landmarker.task": (
        BASE + "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    "selfie_multiclass.tflite": (
        BASE + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
}


def model(name):
    """首次使用时下载模型并核对 SHA-256。"""
    root = Path(os.environ.get("PENCIL_MODEL_DIR", Path.home() / ".cache" / "pencil-portrait-video"))
    path, (url, digest) = root / name, MODELS[name]
    ok = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() == digest
    if not path.exists() or not ok(path):
        root.mkdir(parents=True, exist_ok=True)
        print(f"下载模型 {name} …")
        tmp = path.with_suffix(f".part{os.getpid()}")
        urllib.request.urlretrieve(url, tmp)
        if not ok(tmp):
            tmp.unlink()
            raise SystemExit(f"{name} 校验不一致,可能是网络劫持或上游换了文件")
        tmp.replace(path)
    return str(path)


def analyse(im):
    """返回 478 个人脸关键点和 6 类分割置信度。"""
    import mediapipe as mp
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision

    h, w = im.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    base = lambda n: tasks.BaseOptions(model_asset_path=model(n))
    with vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=base("face_landmarker.task"), num_faces=5)) as m:
        faces = m.detect(image).face_landmarks
    if not faces:
        raise SystemExit("没有认出人脸:换一张正面或四分之三侧脸、五官清楚的照片")
    faces = [np.array([[p.x * w, p.y * h] for p in f]) for f in faces]
    face = max(faces, key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]))
    with vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=base("selfie_multiclass.tflite"), output_confidence_masks=True)) as m:
        seg = np.stack([c.numpy_view().squeeze().copy() for c in m.segment(image).confidence_masks])
    return face, seg, len(faces)


def init(photo, root, crop=None):
    src = cv2.imread(str(photo), cv2.IMREAD_UNCHANGED)
    if src is None:
        raise SystemExit(f"读不了图片:{photo}")
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    if src.shape[2] == 4:
        a = src[..., 3:] / 255.
        src = (src[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    root = Path(root)
    if (root / "project.json").exists():
        raise SystemExit(f"{root} 里已经有工程,换个目录或先移走它")
    H, W = src.shape[:2]
    if crop:
        x0, y0, x1, y1 = [int(v) for v in crop]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        src = src[y0:y1, x0:x1]
        zoom = min(MAX_W / (x1 - x0), 1.18 * MAX_H / (y1 - y0))
    else:
        face, seg, n = analyse(src)
        if n > 1:
            print(f"照片里有 {n} 张脸,取最大的一张;不对就用 --crop 指定")
        fh = np.linalg.norm(face[10] - face[152])
        zoom = FACE_HEIGHT / fh
        cx = face[[234, 454], 0].mean()
        near = np.abs(np.arange(W) - cx) < 1.2 * fh
        rows = np.where(((seg.argmax(0) == HAIR) & near[None]).sum(1) > .04 * fh)[0]
        rows = rows[rows > face[10, 1] - 1.2 * fh]
        top = min(rows.min() if len(rows) else face[10, 1], face[10, 1])
        half = MAX_W / zoom / 2
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
        y0 = int(max(0, top - .22 * fh))
        y1 = int(min(H, y0 + 1.12 * MAX_H / zoom))
        src = src[y0:y1, x0:x1]
    im = cv2.resize(src, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LANCZOS4)
    h, w = im.shape[:2]
    face, seg, _ = analyse(im)
    fh = np.linalg.norm(face[10] - face[152])
    print(f"工作照片 {w}×{h},放大 {zoom:.2f} 倍,脸高 {fh:.0f} 像素")
    if zoom > 1.9:
        print("提醒:原图里的脸偏小,放大后细节有限,有更清晰的照片会更好")
    if fh < 200:
        print("提醒:脸在画面里偏小,五官会比较粗;可以把 --crop 收紧")
    crop_h = min(MAX_H, h)
    ref = min(655 / crop_h, 800 / w)
    layout = dict(scale=SCALE, ox=int((FRAME_W - w * SCALE) / 2), oy=int(690 + (MAX_H - crop_h) * SCALE / 2),
                  crop=crop_h, ref_scale=round(ref, 4), ref_x=int((FRAME_W - w * ref) / 2), ref_y=22)
    (root / "cache").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "photo.png"), im)
    np.savez_compressed(root / "cache" / "detect.npz", landmarks=face, seg=seg.astype(np.float16))
    data = dict(tempo=1.0, music=None, layout=layout, tone={}, paint=[], flow=[], locks=[], lines={}, skip_lines=[])
    (root / "project.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    grid(Project(root))


def labels(pr):
    """分割结果 + 手工补丁 → 每个像素的分区编号。"""
    d = pr.load("detect.npz")
    face = d["landmarks"]
    k = d["seg"].astype(np.float32).argmax(0)
    g = cv2.cvtColor(pr.photo, cv2.COLOR_BGR2LAB)[..., 0] / 255.
    # 只留和脸连在一起的人,去掉背景里的其他人
    fg = cv2.morphologyEx((k > 0).astype(np.uint8), cv2.MORPH_OPEN, ellipse_kernel(5))
    _, comp = cv2.connectedComponents(fg)
    cx, cy = face[1].astype(int)
    seed = comp[np.clip(cy, 0, pr.h - 1), np.clip(cx, 0, pr.w - 1)]
    if seed:
        k = np.where(cv2.dilate((comp == seed).astype(np.uint8), ellipse_kernel(7)) > 0, k, 0)
    # 白衬衫、白裙子单独一类:只画阴影
    cloth = k == CLOTH
    if cloth.any():
        lum = gauss(np.where(cloth, g, 0), 4) / np.maximum(gauss(cloth.astype(float), 4), .05)
        light = cv2.morphologyEx(((lum > .62) & cloth).astype(np.uint8), cv2.MORPH_OPEN, ellipse_kernel(9))
        light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, ellipse_kernel(45))
        light = (gauss(light.astype(float), 2) > .5) & cloth & (lum > .40)
        k[light] = LIGHT_CLOTH
    for item in pr.cfg["paint"]:
        m = polygon_mask(item["polygon"], (pr.h, pr.w), item.get("smooth", 2))
        k[~m if item.get("outside") else m] = LABELS[item["as"]]
    return k, face, g


def grid(pr):
    """带坐标网格的照片和分区图,用来读坐标。"""
    k, face, _ = labels(pr)
    im = np.clip((pr.photo / 255.) ** .75 * 255, 0, 255).astype(np.uint8)
    cols = np.array([[60, 60, 60], [200, 80, 40], [80, 200, 80], [60, 160, 255], [200, 60, 200], [0, 255, 255],
                     [230, 230, 230], [60, 60, 255]], np.uint8)
    part = cv2.addWeighted(im, .5, cols[k], .5, 0)
    for x, y in face:
        cv2.circle(part, (int(x), int(y)), 1, (255, 255, 255), -1)
    f, out = 2, []
    for a in (im, part):
        a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        for v in range(50, pr.w, 50):
            cv2.line(a, (v * f, 0), (v * f, a.shape[0]), (0, 255, 255), 1)
            cv2.putText(a, str(v), (v * f + 2, 14), 0, .45, (0, 255, 0), 1)
        for v in range(50, pr.h, 50):
            cv2.line(a, (0, v * f), (a.shape[1], v * f), (0, 255, 255), 1)
            cv2.putText(a, str(v), (2, v * f - 3), 0, .45, (0, 255, 0), 1)
        out.append(a)
    cv2.imwrite(str(pr.root / "1_grid.png"), out[0])
    cv2.imwrite(str(pr.root / "1_regions.png"), out[1])
