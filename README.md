# 通用数学证明思维蒸馏实验台（含 UTM MAT139H5 题库）

面向**任意大学数学证明题**的 1–5 人受控实验平台（内置 **UTM MAT139H5 无穷级数** 与跨分支示范包）：通过三层主动采集（文本/LaTeX 实时预览 + iPad/鼠标手写画板撤销与擦除前快照 + 真草稿纸拍照/Ctrl+V 截图识别）捕获学生原有思路，支持 **Google Colab 低显存 GPU（T4 16G / L4 24G）4-bit QLoRA + 迭代式 DPO 训练**与 **BYO-Chat 零 API 网页手动桥接**双模式，最终以“思维 Diff + If-Then 补丁 + 双栏对照 + 变体迁移测验 + 跨学科元技能补丁本 + A/B 实验数据报表”形成完整研究闭环。

## 1. 一键启动（Windows，零独显要求）

```powershell
# 直接运行一键脚本（自动检查虚拟环境、生成 .env 并打开浏览器）
.\start.ps1
```

若想在桌面或项目目录生成一键快捷方式（“努力学习的奶龙”图标 `assets/nailong-study.ico`）：

```powershell
# 同时在项目目录与桌面创建 "MAT139 思维蒸馏实验台.lnk"
.\create_shortcut.ps1

# 或仅在当前项目目录 / 仅在桌面创建
.\create_shortcut.ps1 -ProjectOnly
.\create_shortcut.ps1 -DesktopOnly
```

或手动启动：

```powershell
.\.venv\Scripts\python.exe -m mat139_tutor.app
# 浏览器打开 http://127.0.0.1:8000
```

## 2. 多单元题库与自由录题（Universal Math Proof Engine）

- **顶栏多单元切换器 (`#unitSelect`)**：
  - `mat139_series`：内置 UTM MAT139H5 无穷级数收敛/发散核心题与配对变体题（12 对 / 24 题）；
  - `universal_showcase`：通用数学证明泛用示范包，覆盖微积分极限与中值定理、离散数学归纳与反证、线性代数结构证明、初等数论与实分析基础 **4 大数学分支**（8 对 / 16 题）及通用证明起跑线与工具卡；
  - `custom_intake`：自由录题库，存放所有自由贴题/拍题或 BYO-Chat 导入的任意数学证明题；
  - 支持点击顶栏 **“导入单元包”** 上传自定义 `.json` / `.zip` 单元包（`POST /api/units/import`），导入后自动刷新并切换。
- **自由录题 / 拍题弹窗 (`＋ 自由录题 / 拍题`)**：
  - **AI 一键解析 / 拍题 OCR**：上传或直接 `Ctrl+V` 粘贴题目截图（`POST /api/problems/ocr-statement`），自动回填 LaTeX 题干、学科提示与可选参考解答并实时预览；提交后调用 `POST /api/problems/intake`，自动生成结构化已知前提/待证目标、专属前置概念卡片（`prerequisite_cards`）、逻辑核验清单（`mandatory_checks`）与同构配对变体题；
  - **BYO-Chat 零 API 建题**：一键生成并复制建题 Prompt（`POST /api/problems/intake/byo-prompt`），粘贴到 ChatGPT / Gemini 网页版后将返回的 JSON 贴回导入（`POST /api/problems/intake/byo-import`）。
- **Adversarial Critic 双路校验与软警告规则**：
  - 若录题时自带标准参考解答，状态标为 `user_provided`；
  - 若留空参考解答，系统会执行“生成参考证明 + 独立反驳审查”双路校验，并将参考证明标为 `ai_generated_unverified`（附带 `critic_warnings` 警示清单）；
  - **软警告不阻断**：Tab 3 学习界面会在顶部显示醒目琥珀色软警告横幅（不阻断学习与变体提交），而 Tab 2 抽检页面支持在线编辑参考证明/核验清单并一键确认升级为 `ai_verified_by_human`（`PATCH /api/problems/{problem_id}/verify-reference`），Tab 2/3 实时生效；
  - 若主导者在 Tab 2 明确将某教学项标为 `rejected_fallacy`（存在伪证），Tab 3 仍严格以 HTTP `403` 拦截。

## 3. API Key 与零成本桥接说明

- **Live API 模式**（推荐 Google AI Studio Gemini API Key，同时覆盖题目/草稿视觉识图、自由录题合成、初筛与强推理严判）：复制 `.env.example` 为 `.env` 并填入 `LLM_API_KEY`；
- **离线模拟模式**：不填 Key 即可直接打开网页体验完整多单元交互与自由录题流程；
- **BYO-Chat 零 API 桥接模式**（Tab 2 右侧 & 自由录题弹窗第 2 页）：一键复制 Prompt 粘贴到已有的 ChatGPT / Gemini 网页版，再把返回的 JSON 贴回导入，零额外 API 费用即可跑通小实验。

## 4. 实验主导者 1 小时提前复习手册

在开始给朋友做 MAT139H5 实验前，强烈建议先花 45–60 分钟读一遍 [docs/mat139-reviewer-cheat-sheet.md](docs/mat139-reviewer-cheat-sheet.md)，里面整理了 MAT139H5 六大级数判别法全部必写前提与 10 大 AI 伪证陷阱，帮你一眼把关抽检质量。

## 5. 完整 1–5 位朋友 A/B 受控实验操作流

0. **零基础起跑线（Tab 0）**：随顶栏 `#unitSelect` 动态渲染对应单元的定义、基准尺、工具卡与热身小测；若当前为 `custom_intake` 等无统一热身题的单元，自动切换为**“自由录题专属迷你起跑线浏览区”**，汇总展示每道自录题的 `prerequisite_cards` 卡片。
1. **学生采集（Tab 1）**：选单元与学生 ID（如 `friend_01`），完成证明题草稿捕捉（文字/LaTeX 实时预览、手写画板自动记停顿与擦除前快照、拍照上传或 `Ctrl+V` 粘贴截图）。题干下方提供可折叠的**已知前提（Assumptions）与待证目标（Goal）**，开卷定理小抄会自动将**本题专属前置卡片置顶**并合并当前单元工具卡（静默记录 `theorem_peek`）。
2. **训练或桥接（二选一，支持跨领域 `problems_snapshot.json` 快照）**：
   - **完整 Colab 训练**：点击顶部“导出 `student_bundle.zip`”（自动按当前单元打包 `traces.json` 与含配对变体题的 **`problems_snapshot.json`**），传至 Google Drive，打开 `colab/train_and_generate.ipynb` 在 T4/L4 GPU 上一键训练任意学科题目，再将产出的 `outputs/teaching_bundle.zip` 导回 Tab 2；
   - **零等待快速体验 / BYO-Chat**：点顶部“本地模拟生成教学包”，或在 Tab 2 使用 BYO-Chat 粘贴 ChatGPT/Gemini 网页版 JSON。
3. **主导者零伪证抽检与在线核验（Tab 2）**：支持按“仅当前单元 / 全部单元”查看待审项，展示学科徽章、`mandatory_checks` 核验清单及配对变体题折叠预览。对于 `ai_generated_unverified` 题目，可直接展开修订参考证明与核验清单并一键标记为 `ai_verified_by_human`。也可在此复制带 `&unit=...&student_view=1` 的盲法学生链接（自动锁定学生 ID 与单元，隐藏录题/导入/抽检入口）。
4. **实验组 vs 对照组教学与变体测验（Tab 3）**：
   - 若参考证明仍为 `ai_generated_unverified`，顶部显示软警告横幅及 `critic_warnings`，但不阻断学习与变体提交；
   - 实验组展示思维 Diff + If-Then 补丁 + 双栏对照 + 遮罩回填；对照组严格屏蔽补丁与 Diff，仅展示标准参考证明；
   - 两组均需独立提交**同补丁变体迁移题**证明（自动计时与严谨判定）并填写 1–5 分主观贴合度评分。
5. **跨学科元技能补丁本与 A/B 报表导出（Tab 4）**：
   - 补丁本支持按**单元 (`#patchUnitFilter`)** 与 **8 大标准元技能 (`#patchSkillFilter`)** 双维筛选，每张补丁卡显示元技能中文徽章与触发次数，可一键打印考前 1 页速查卡；
   - A/B 报表支持按单元筛选或全部单元汇总（`#analyticsUnitFilter`），查看实验组 vs 对照组首交/最终通过率、净提升（Transfer Lift）、零伪证率与平均 KL，并同步导出对应范围的 CSV / Markdown 报告。

## 6. 自动化测试与 Colab 静态自检

```powershell
# 全量单元测试、API 测试与前端契约测试
.\.venv\Scripts\pytest.exe tests/ -v

# Colab Notebook AST 语法与模块符号静态自检
.\.venv\Scripts\python.exe scripts\verify_colab_notebook.py
```
