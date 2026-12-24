---
name: pencil-portrait-video
description: 把一张人像照片做成“铅笔画教程”竖屏视频：红笔在照片上标线，铅笔在纸上起形、排线、加深，最后擦软轮廓、揉皮肤、理发丝，全程一只手一支笔。用户给出人像照片，说“做成铅笔画视频”“照片转手绘过程”“素描教程视频”“pencil drawing video”时使用。只要一张静态素描图、要讲解类手绘动画、或照片里没有人脸时不用。
---

# 铅笔画教程视频

输入一张人像照片，输出 1080×1920、30 帧的绘制过程视频，默认约 3 分半到 4 分钟。

核心做法：**先定成品，再倒推过程。** 先算出成品画上每一处该有多深，再让几万笔排线一笔一笔接近它，结尾由手里的工具把画面收到成品。成品不好看，过程一定不好看，所以第 2 步不过关就不往下走。

## 准备

- `ffmpeg`、`ffprobe` 在 PATH 里；Python 3.10 以上。
- 第一次使用时，在本 Skill 目录里建虚拟环境并装依赖：

  ```bash
  python3 -m venv <SKILL_DIR>/.venv
  <SKILL_DIR>/.venv/bin/python -m pip install -r <SKILL_DIR>/requirements.txt
  ```

- 以下用 `PV` 代表 `<SKILL_DIR>/.venv/bin/python <SKILL_DIR>/scripts/pencil_video.py`。首次 `init` 会下载两个 MediaPipe 模型（共约 20 MB）并核对 SHA-256。

## 流程

每一步都要**打开图片看**，看过再往下走。标准见 [references/tuning.md](references/tuning.md)。

1. **建工程**：`PV init 照片 工程目录`。看 `1_regions.png`：头发蓝、脸橙、脖子和手臂绿、衣服紫、白衣服白、饰品和眼镜黄、手红。
   - 分区错了（漏了一块、把背景里的人算进来、手没有单独分出来），在 `project.json` 的 `paint` 里补多边形，坐标从 `1_grid.png` 读。
   - 裁得不对，换个目录重新 `init --crop X0 Y0 X1 Y1`（原图像素）。
2. **定成品**：`PV target 工程目录`。看 `2_final.png` 和 `2_face.png`。和照片对比：像不像、皮肤柔不柔、头发有没有层次。不满意就改 `tone`、`paint`、`flow`，重跑这一步，通常要 1–3 轮。
3. **排过程**：`PV plan 工程目录`，再 `PV sheet 工程目录`。看 `3_lines.png`（红线要贴着照片，关键结构不能少）和 `3_process.png`（21 帧总览）。缺的线在 `lines` 里补。
4. **给用户看** `2_final.png` 和 `3_process.png`，问一次要不要改。用户说过不用问的，直接继续。
5. **出片**：`PV render 工程目录`，得到 `video.mp4`。渲染要几分钟，放后台跑。结尾会自动检查尺寸、帧数、音轨和末帧。
6. **交付**：抽 3–5 帧看过，再报告时长、文件路径和看得出来的不足。

配置字段见 [references/config.md](references/config.md)。

## 不能省的

- **照片权利**：公开发布前，请用户确认有照片的使用权和本人的同意。看起来是名人、网络图片时主动提醒，不要去猜是谁。
- **如实标注**：手是 AI 生成的图片，画是程序画的。提醒用户发布时写明，不能说成真人实拍。
- **配乐**：不自带音乐。用户给了有权使用的音乐，才在 `project.json` 的 `music` 填路径。
- **不改人**：只把照片画成铅笔画，不改长相、身材和衣着，不拿来丑化别人。
- 说“像不像”以打开的图为准；没看过的不说没问题。
