"""第 5 步:交付前检查。"""
import json
import subprocess

import cv2
import numpy as np

from .common import FPS, FRAME_H, FRAME_W, Project


def check(root):
    pr = Project(root)
    out = pr.root / "video.mp4"
    if not out.exists():
        raise SystemExit("还没有 video.mp4,先运行 render")
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(out)],
                                     capture_output=True, text=True, check=True).stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = any(s["codec_type"] == "audio" for s in info["streams"])
    sec, bad = float(info["format"]["duration"]), []
    if (v["width"], v["height"]) != (FRAME_W, FRAME_H):
        bad.append("尺寸不是 1080×1920")
    if abs(int(v["nb_frames"]) / FPS - sec) > .2:
        bad.append("帧数和时长对不上")
    if bool(pr.cfg["music"]) != audio:
        bad.append("配乐设置和成片音轨不一致")
    # 末帧应当就是定稿
    cap = cv2.VideoCapture(str(out))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(v["nb_frames"]) - 3)
    ok, last = cap.read()
    cap.release()
    if not ok:
        bad.append("读不出末帧")
    else:
        want = cv2.imread(str(pr.root / "2_final.png"))
        y = int(pr.oy)
        diff = np.abs(cv2.GaussianBlur(last[y:], (0, 0), 3).astype(float) - cv2.GaussianBlur(want[y:], (0, 0), 3)).mean()
        cv2.imwrite(str(pr.root / "final_frame.png"), last)
        if diff > 6:
            bad.append(f"末帧和定稿差 {diff:.1f},精修没有收干净")
    print(f"成片 {out}\n{sec:.1f} 秒,{v['nb_frames']} 帧,{int(info['format']['size']) / 1e6:.0f} MB,"
          f"{'有配乐' if audio else '无声'}")
    if bad:
        raise SystemExit("检查没通过:" + ";".join(bad))
    print("检查通过")
