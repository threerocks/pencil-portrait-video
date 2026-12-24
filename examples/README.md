# 示例

两张照片都是 AI 生成的虚构人物，不对应任何真人。

| 目录 | 特点 | 手工补了什么 |
|---|---|---|
| `long-hair` | 长发、深色西装、白 T 恤 | 西装翻领、袖缝和领口的线稿 |
| `glasses` | 小卷银发、胡子、细框眼镜、毛衣；`tempo` 0.5 的短版 | 镜框线稿 |

复现（`pv` 的定义见仓库首页）：

```bash
pv init examples/glasses/source.png out
cp examples/glasses/project.json out/project.json
pv all out
```

想看全自动的效果，跳过 `cp` 那一步。
