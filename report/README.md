# CAVIAR 实验报告 LaTeX 工程

- `CAVIAR_实验报告.pdf`：43 页最终报告。
- `main.tex`：主文件（导言区、封面、摘要、目录、参考文献入口）。
- `body1.tex`：第 1--5 章（数据、基本画像、问题一至问题三）。
- `body2.tex`：第 6--11 章（问题四至问题六、补充探索、结论、分工、附录）。
- `figs/`：报告专用裁剪图（网络总览、四状态对比）。

工程包已按 `main.tex` 的相对路径包含报告引用的全部图片：`figures/`、`explore_nonkey/figures/` 与 `report/figs/`。

编译（需要 TeX Live + ctex + XeLaTeX）：

```bash
xelatex main.tex
xelatex main.tex
```

生成 `main.pdf`；交付文件名可复制为 `CAVIAR_实验报告.pdf`。
