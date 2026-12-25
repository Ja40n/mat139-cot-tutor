<p align="right">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

# UTM MAT137 / MAT139 · Proof Studio（双语微积分证明思维工作台）

面向 **UTM MAT139H5（积分微积分与无穷级数，主战区）** 与 **UTM MAT137H5（微分微积分与极限证明）** 的中英双语数学证明训练与 1–5 人受控实验平台：内置 **7 大分章证明单元 / 48 对 96 道精选证明题**（所有原题干与标准证明保留原汁原味的 UTM 英文，界面、导学、补丁、提示词与文档完整支持 **EN / 中文** 实时切换），同时支持任意学科自由录题与动态单元包导入。

工作台通过三层主动采集（文本/LaTeX 快捷符号栏与实时预览 + 手写画板撤销与擦除前快照 + 真草稿纸拍照/`Ctrl+V` 截图识别）捕获学生原有思路，支持 **Google Colab 低显存 GPU（T4 16G / L4 24G）4-bit QLoRA + 迭代式 DPO 训练** 与 **BYO-Chat 零 API 网页手动桥接** 双模式，最终以“示范例题不剧透 → 思维 Diff + If-Then 补丁 → 双栏对照 → 变体迁移测验 → 跨单元元技能补丁本 → A/B 实验数据报表”形成完整证明训练闭环。

---

## 1. 双版本发行包与顶部实时 `EN / 中文` 切换

每次 GitHub Release（[Releases](https://github.com/Ja40n/mat139-cot-tutor/releases)）均同步提供英文默认版与中文默认版两个开箱即用压缩包，以及配套的 Colab 训练脚本。两个版本共用同一套双语代码，打开网页后均可点击顶栏 **`EN / 中文`** 按钮实时切换（也支持 URL 参数 `?lang=en` / `?lang=zh`）：

| 下载包 | 默认启动语言 | 适用场景 |
| :--- | :---: | :--- |
| `mat139-cot-tutor-v0.4.0-en.zip` | **英文默认 (`DEFAULT_LANG=en`)** | 贴合 UTM MAT137H5 / MAT139H5 全英文课程环境、助教或英文优先使用者 |
| `mat139-cot-tutor-v0.4.0-zh.zip` | **中文默认 (`DEFAULT_LANG=zh`)** | 中文母语学习者开箱即用（界面、导学、补丁为中文，原题干保留 UTM 英文） |
| `train_and_generate_v0.4.0.ipynb` | Colab 训练脚本 | 可选的 T4 / L4 GPU QLoRA + DPO 个性化微调流水线 |

---

## 2. 一键启动（零独显要求）

### Windows 一键启动

```powershell
# 自动检查并创建 .venv、从 .env.example 初始化 .env，并在就绪后自动打开浏览器
.\start.ps1
```

可选创建桌面或项目目录快捷方式（带 `assets/nailong-study.ico` 图标）：

```powershell
.\create_shortcut.ps1
# 或仅在当前项目目录 / 仅在桌面创建：
.\create_shortcut.ps1 -ProjectOnly
.\create_shortcut.ps1 -DesktopOnly
```

### 手动启动（Windows / macOS / Linux）

```bash
python -m venv .venv
# Windows: .venv\Scripts\pip install -e ".[dev]"
# macOS/Linux: .venv/bin/pip install -e ".[dev]"

# Windows: .venv\Scripts\python -m mat139_tutor.app
# macOS/Linux: .venv/bin/python -m mat139_tutor.app
# 浏览器打开 http://127.0.0.1:8000（或 http://127.0.0.1:8000/?lang=zh）
```

---

## 3. 7 大内置微积分证明单元（96 题）与自由录题

顶栏课程分组切换器（`#unitSelect`，`<optgroup>` 分组，默认进入 `mat139_darboux`）：

- **MAT139H5 · 积分与级数证明（4 单元 / 60 题）**：
  1. `mat139_darboux`：Darboux 上/下和、分划加细与可积性证明（6 对 / 12 题）；
  2. `mat139_ftc_and_inequalities`：微积分基本定理 FTC I/II、积分中值定理、对称换元、分部递推与 Cauchy-Schwarz（6 对 / 12 题）；
  3. `mat139_improper_and_taylor`：Type I/II 反常积分、内部奇点拆分、Taylor Lagrange 余项误差界与幂级数端点检验（6 对 / 12 题）；
  4. `mat139_series`：无穷级数收敛与发散证明（12 对 / 24 题，保留全部原有 ID 并补齐前提、必检清单与独立示范例题）；
- **MAT137H5 · 微分与极限证明（3 单元 / 36 题）**：
  5. `mat137_logic_and_limits`：$\varepsilon$-$\delta$ / $\varepsilon$-$N$ 极限、夹逼定理、单调有界与数学归纳法（6 对 / 12 题）；
  6. `mat137_continuity_and_bounds`：连续性、IVT/EVT、一致连续正反证与上确界 $\varepsilon$-刻画（6 对 / 12 题）；
  7. `mat137_derivatives_and_mvt`：导数定义、IVT+Rolle 唯一实根、MVT 不等式、零导数连通性与 Fermat/L'Hôpital 陷阱（6 对 / 12 题）；
- **自由录题与导入**：
  - `custom_intake` 存放自由录题与一键生成的「举一反三」新题；
  - 顶栏 `⋯` 菜单支持导入自定义 `.json` / `.zip` 单元包（`POST /api/units/import`）。

### 证明过程体验增强

- **Tab 0 示范例题不剧透**：每道核心题均配独立同构示范例题（`worked_examples`），可展开简明证明并一键跳「去做对应练习题」，绝不剧透练习题本身的参考证明；
- **Tab 1 LaTeX 快捷符号栏 & 必写前提自查**：草稿箱上方内置 `\int_a^b`、`U(f,P)`、`L(f,P)`、`\sum`、`\lim`、`\varepsilon`、`\delta`、`\forall`、`\exists`、`\le`、`\ge`、`\implies`、`\frac{}{}` 一键光标插入按钮与 KaTeX 实时预览，题干下方折叠展示已知前提、待证目标与必写前提自查（`mandatory_checks`）；
- **自由录题 / 拍题与双路复核（`＋ 录题`）**：
  - 支持直接贴题干、上传或 `Ctrl+V` 贴图 OCR（`POST /api/problems/ocr-statement`），或使用零 API 的网页 AI 导入；
  - 留空参考解答时自动走 **Adversarial Critic** 双路复核并标注 `ai_generated_unverified`（Tab 3 顶部显示不阻断学习的软警告横幅，Tab 2 支持在线修订并升级为 `ai_verified_by_human`）。

---

## 4. API 模式与零成本 BYO-Chat 桥接

- **离线模拟模式（默认，零配置）**：不填 Key 即可直接体验完整 7 单元交互、16 策略微积分/级数双语诊断与自由录题流程；
- **Live API 模式**：复制 `.env.example` 为 `.env` 并填入 `LLM_API_KEY`（推荐 Google AI Studio Gemini OpenAI 兼容接口，或 OpenAI/DeepSeek/OpenRouter）。可通过 `DEFAULT_LANG=zh` 或 `DEFAULT_LANG=en` 指定默认启动语言；
- **BYO-Chat 零 API 桥接模式**（Tab 2 与录题弹窗第 2 页）：一键复制结构化 Prompt 粘贴到 ChatGPT / Gemini 网页版，再把返回的 JSON 贴回导入，零额外 API 费用即可跑通完整实验。

---

## 5. 主导者与审校防伪证速查手册

在抽检微积分证明思维链前，建议阅读零伪证速查手册：

- 简体中文：[docs/mat139-reviewer-cheat-sheet.md](docs/mat139-reviewer-cheat-sheet.md)
- English: [docs/mat139-reviewer-cheat-sheet.en.md](docs/mat139-reviewer-cheat-sheet.en.md)

---

## 6. 完整 1–5 人 A/B 受控实验流程

0. **例题与热身（Tab 0）**：先看不剧透的示范例题与概念/工具卡，再做 4 题快速热身（系统自动静默记录初始盲区）。
1. **三层做题采集（Tab 1）**：使用文字/LaTeX 快捷栏或手写画板作答（静默记录停顿、删改、擦除快照与翻定理卡 `theorem_peek`），提交后回答简短追问与诊断微探针。
2. **生成教学补丁（三选一）**：
   - 本地零等待体验：顶栏 `⋯ → 生成教学补丁`；
   - 完整 Colab GPU 训练：顶栏 `⋯ → 导出数据包 (.zip)` → 在 Colab 打开 `colab/train_and_generate.ipynb` 跑完 T4/L4 训练 → 将 `teaching_bundle.zip` 导回 Tab 2；
   - 零 API 网页桥接：在 Tab 2 使用「网页 AI 手动桥接」粘贴 ChatGPT / Gemini 返回的 JSON。
3. **主导者零伪证抽检（Tab 2）**：对照 `mandatory_checks` 逐题审校（标为 `rejected_fallacy` 的题项会在 Tab 3 以 HTTP `403` 严格拦截），配置实验组/对照组并复制带 `&lang=...&student_view=1` 的盲法学生链接。
4. **实验组 vs 对照组精学与变体测验（Tab 3）**：实验组展示思维 Diff + If-Then 补丁 + 双栏对照 + 遮罩回填；对照组仅展示标准参考证明。两组均需独立提交配对变体迁移题证明并填写 1–5 分主观贴合度评分。
5. **跨单元元技能补丁本与报表导出（Tab 4）**：支持按单元与 8 大标准元技能筛选并一键打印考前速查卡；A/B 报表支持按单元或全局汇总，一键导出 CSV 与中/英文 Markdown 报告。

---

## 7. 自动化测试与双版本打包验证

```powershell
# 全量单元测试、API 测试、题库与双语零残留测试
.\.venv\Scripts\pytest.exe tests/ -v

# Colab Notebook AST 语法与符号静态自检
.\.venv\Scripts\python.exe scripts\verify_colab_notebook.py

# 一键构建英文版 & 中文版发行包 + Colab Notebook 到 dist/
.\.venv\Scripts\python.exe scripts\build_release.py 0.4.0
```
