#!/usr/bin/env python3
"""照片 → 铅笔画教程视频。用法见 --help 或 SKILL.md。"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("_stills", "_segment"):   # 渲染子进程
        from pencil import render
        a = sys.argv[2:]
        return render.stills(a[0], a[1], a[2:]) if sys.argv[1] == "_stills" else render.segment(a[0], int(a[1]), int(a[2]), a[3])
    ap = argparse.ArgumentParser(description="照片 → 铅笔画教程视频")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="裁图、认脸、分区,建工程目录")
    p.add_argument("photo")
    p.add_argument("project")
    p.add_argument("--crop", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"), help="手动指定原图裁切范围(像素)")
    for name, text in (("target", "算出成品画 2_final.png"), ("plan", "生成线稿和排线 3_lines.png"),
                       ("sheet", "抽帧看过程 3_process.png"), ("render", "渲染成片 video.mp4"), ("check", "检查成片"),
                       ("preview", "依次运行 target、plan、sheet"), ("all", "依次运行 target、plan、sheet、render")):
        sub.add_parser(name, help=text).add_argument("project")
    a = ap.parse_args()
    if a.cmd in ("render", "all", "check") and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("需要 ffmpeg 和 ffprobe,先安装")
    from pencil import check, detect, plan, render, target
    steps = dict(target=target.build, plan=plan.build, sheet=render.sheet, render=render.video, check=check.check)
    if a.cmd == "init":
        return detect.init(a.photo, a.project, a.crop)
    todo = dict(preview=("target", "plan", "sheet"), all=("target", "plan", "sheet", "render")).get(a.cmd, (a.cmd,))
    for s in todo:
        steps[s](a.project)


if __name__ == "__main__":
    main()
