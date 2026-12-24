<div align="center">

# pencil-portrait-video

**一张人像照片，变成一条铅笔画教程视频。**

红笔标照片，铅笔起形、排线、加深、精修，全程一只手一支笔。

[![version](https://img.shields.io/badge/version-1.0.0-1f6feb)](https://github.com/threerocks/pencil-portrait-video/releases)
[![license](https://img.shields.io/badge/license-MIT-2ea043)](LICENSE)
[![python](https://img.shields.io/badge/python-%E2%89%A5%203.10-3776ab)](#依赖)
[![skill](https://img.shields.io/badge/Agent%20Skill-Claude%20Code%20%7C%20Codex-8957e5)](#安装)

[看效果](#效果) · [安装](#安装) · [使用](#使用) · [手把手教程](docs/tutorial.md) · [工作原理](#工作原理) · [English](#english)

</div>

![照片、起形、排线、成品](docs/images/hero.jpg)

## 效果

<div align="center">
<img src="docs/images/demo.gif" width="300" alt="过程快放">
</div>

完整成片在 [Releases](https://github.com/threerocks/pencil-portrait-video/releases/latest)：长发（3 分 33 秒）和眼镜（1 分 52 秒，`tempo` 设为 0.5）。

- **是画出来的，不是滤镜。** 每条视频两到四万笔排线，每笔有自己的位置、方向和轻重。
- **先定成品，再倒推过程。** 十几秒就能看到成品画，满意了再渲染。
- **自动起稿，可以精调。** 五官、头发走向、线稿都自动识别；哪里不对，改一个 JSON 文件。
- **不同的人分开处理。** 直发和卷发、深浅肤色、白衬衫、眼镜、举起的手，各有画法。
- **本机运行。** 识别和渲染都在你的电脑上，程序不上传照片，也不需要显卡和 API Key。用 AI 工具操作时，照片会按那个工具自己的规则处理。

> 示例人像是 AI 生成的虚构人物，不对应任何真人。

## 安装

**Claude Code**

```bash
claude plugin marketplace add threerocks/pencil-portrait-video
claude plugin install pencil-portrait-video@pencil-portrait-video
```

**Codex 和其他支持 Skill 的工具**：克隆仓库，把 Skill 文件夹链接到它的 Skill 目录。以 Codex 为例：

```bash
git clone https://github.com/threerocks/pencil-portrait-video.git
mkdir -p ~/.codex/skills
ln -s "$PWD/pencil-portrait-video/skills/pencil-portrait-video" ~/.codex/skills/
```

### 依赖

- Python 3.10 以上（在 3.12 上测试）
- ffmpeg（含 ffprobe）
- 内存建议 16 GB 以上。渲染会按内存和核数自动决定开几个进程

Python 包由 Skill 装进自己的虚拟环境。首次运行会下载两个 MediaPipe 模型，约 20 MB，并核对 SHA-256。

## 使用

### 让 AI 来做

把照片拖进对话，然后说：

```text
用 pencil-portrait-video 把这张照片做成铅笔画教程视频。
先给我看成品画和过程总览，我确认以后再渲染。
```

看到问题直接说，例如“皮肤再柔一点”“翻领没画出来”“时长减半”。每一步看什么、怎么说，见[手把手教程](docs/tutorial.md)。

### 自己用命令行

```bash
cd pencil-portrait-video/skills/pencil-portrait-video
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
alias pv="$PWD/.venv/bin/python $PWD/scripts/pencil_video.py"

pv init me.jpg out      # 裁图、认脸、分区
pv preview out          # 成品画 + 线稿 + 过程总览
pv render out           # 渲染 out/video.mp4
```

| 命令 | 输出 | 看什么 |
|---|---|---|
| `init` | `1_grid.png` `1_regions.png` | 分区有没有错 |
| `target` | `2_final.png` `2_face.png` | 像不像，皮肤和头发柔不柔 |
| `plan` | `3_lines.png` | 线稿有没有缺 |
| `sheet` | `3_process.png` | 过程是否自然 |
| `render` | `video.mp4` `final_frame.png` | 渲染后自动检查 |

渲染耗时参考：14 核、36 GB 内存的 Mac 上，3 分 33 秒的视频渲染 3 分 12 秒，1 分 52 秒的渲染 1 分 53 秒（1080×1920，30 帧/秒，8 个进程）。

精调用工程目录里的 `project.json`：

```json
{
  "tempo": 0.5,
  "music": "bgm.mp3",
  "tone": { "hair_curl": 1, "skin_detail": 1.0 },
  "paint": [{ "as": "hand", "polygon": [[127, 890], [140, 850], [163, 755]] }]
}
```

全部字段见 [config.md](skills/pencil-portrait-video/references/config.md)，常见问题怎么改见 [tuning.md](skills/pencil-portrait-video/references/tuning.md)。

## 工作原理

```text
照片 ─▶ detect ─▶ target ─▶ plan ─▶ render ─▶ check
       关键点     成品画     线稿     逐帧        尺寸、帧数
       分区       密度图     排线     手和影子    音轨、末帧
```

1. **detect**：MediaPipe 给出 478 个面部关键点和头发、皮肤、衣服、饰品分区。
2. **target**：算出成品画上每一处的石墨密度。头发用结构张量求方向，再用线积分卷积拉出发丝。
3. **plan**：从关键点和分区轮廓得到线稿；再反复找“离成品还差最多”的地方补笔，按小块排好先后。
4. **render**：逐帧落笔。手按笔迹移动，弯处慢、直处快，带影子和运动模糊。精修阶段由橡皮、擦笔、铅笔把画面带到成品。
5. **check**：检查成片，并比对末帧和定稿。

```text
skills/pencil-portrait-video/
├── SKILL.md            AI 的操作步骤
├── scripts/            pencil_video.py 和各步骤代码
├── assets/hands/       5 张 AI 生成的手
└── references/         配置字段、调整方法
docs/tutorial.md        手把手教程
examples/               两个示例的照片和配置
tests/                  快速测试
```

## 局限

- 手是静态图片，手指不会弯曲。
- 纯侧脸、低头、脸被大面积遮挡时认不准。
- 话筒、电脑等挡住身体时，边界要手工补。
- 只画最大的一张脸，不支持多人。
- 在 macOS 上测试过；Linux 和 Windows 没有测试。

## 使用前请注意

- 公开发布前，确认你有照片的使用权，并得到照片里的人同意。
- 发布时写明画面由程序生成、手为 AI 图片，不要说成真人实拍。
- 仓库不含音乐。请用你有权使用的音乐。

## 开发

```bash
python -m unittest discover tests
```

测试不需要照片和模型。遇到效果问题，提 Issue 时请附 `project.json` 和 `1_regions.png`，照片里是别人的话请先征得同意。

## 致谢与许可

- 视频形式受 X 上 @SANTOS CREATION 的铅笔肖像教程启发。仓库不含原视频的任何画面。
- 人脸关键点和分割使用 [MediaPipe](https://github.com/google-ai-edge/mediapipe) 的模型，运行时从官方地址下载。
- 代码、手部图片和示例图以 [MIT](LICENSE) 许可发布。

## English

Turn one portrait photo into a vertical (1080×1920) pencil-drawing tutorial video: a red pen marks the photo, a pencil sketches, hatches, shades and refines on paper, with one hand and one tool on screen at a time.

It is an Agent Skill for Claude Code, Codex and similar tools, and also a plain Python CLI. Detection and rendering run locally; no GPU or API key is needed.

```bash
pv init me.jpg out && pv preview out && pv render out
```

The final drawing is computed first, then tens of thousands of strokes are planned backwards from it. Demo portraits are AI-generated fictional people. Please make sure you have the rights to any photo you use, and label published videos as computer-generated.
