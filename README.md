# UTM MAT137 / MAT139 · Proof Studio（微积分证明思维蒸馏工作台）

面向 **UTM MAT139H5（积分微积分与无穷级数，主战区）** 与 **UTM MAT137H5（微分微积分与极限证明）** 的极简数学证明训练与 1–5 人受控实验平台（内置 **7 大分章证明单元 / 48 对 96 道精选证明题**，同时保留任意学科自由录题与动态单元包导入能力）：通过三层主动采集（文本/LaTeX 快捷符号栏与实时预览 + 手写画板撤销与擦除前快照 + 真草稿纸拍照/Ctrl+V 截图识别）捕获学生原有思路，支持 **Google Colab 低显存 GPU（T4 16G / L4 24G）4-bit QLoRA + 迭代式 DPO 训练**与 **BYO-Chat 零 API 网页手动桥接**双模式，最终以“示范例题不剧透 → 思维 Diff + If-Then 补丁 → 双栏对照 → 变体迁移测验 → 跨单元元技能补丁本 → A/B 实验数据报表”形成完整证明训练闭环。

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

## 2. 7 大内置微积分证明单元（96 题）与自由录题

- **顶栏课程分组切换器 (`#unitSelect`，`<optgroup>` 分组，默认进入 `mat139_darboux`)**：
  - **MAT139H5 · 积分与级数证明（4 单元 / 60 题）**：
    1. `mat139_darboux`：Darboux 上/下和、分划加细与可积性证明（6 对 / 12 题）；
    2. `mat139_ftc_and_inequalities`：微积分基本定理 FTC I/II、积分中值定理与积分不等式（6 对 / 12 题）；
    3. `mat139_improper_and_taylor`：Type I/II 反常积分、Taylor Lagrange 余项与幂级数端点检验（6 对 / 12 题）；
    4. `mat139_series`：无穷级数收敛与发散证明（12 对 / 24 题，完整保留原有 ID 并补齐前提、必检清单与独立示范例题）；
  - **MAT137H5 · 微分与极限证明（3 单元 / 36 题）**：
    5. `mat137_logic_and_limits`：$\varepsilon$-$\delta$ / $\varepsilon$-$N$ 极限、夹逼定理、单调有界与数学归纳法（6 对 / 12 题）；
    6. `mat137_continuity_and_bounds`：连续性、IVT/EVT、一致连续正反证与上确界 $\varepsilon$-刻画（6 对 / 12 题）；
    7. `mat137_derivatives_and_mvt`：导数定义、IVT+Rolle 唯一实根、MVT 不等式、零导数连通性与 Fermat/L'Hôpital 陷阱（6 对 / 12 题）；
  - **自由录题与导入**：`custom_intake` 存放自由录题 / 举一反三新题，并支持从顶栏 `⋯` 菜单导入自定义 `.json` / `.zip` 单元包（`POST /api/units/import`）。
- **证明过程体验增强**：
  - **Tab 0 示范例题不剧透**：每道核心题均配独立同构示范例题（`worked_examples`），可展开简明证明并一键跳「去做对应练习题」，绝不剧透练习题本身的参考证明；
  - **Tab 1 LaTeX 快捷符号栏 & 必写前提自查**：草稿箱上方内置 `\int_a^b`、`U(f,P)`、`L(f,P)`、`\sum`、`\lim`、`\varepsilon`、`\delta`、`\forall`、`\exists`、`\frac{}{}` 等一键光标插入按钮，题干下方折叠卡展示已知前提、待证目标与必写前提自查（`mandatory_checks`）。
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

## 4. 实验主导者与审校防伪证速查手册

在抽检微积分证明思维链前，建议阅读 [docs/mat139-reviewer-cheat-sheet.md](docs/mat139-reviewer-cheat-sheet.md)，里面系统整理了 MAT139 积分（Darboux / FTC / 反常积分 / Taylor / 级数）与 MAT137 微分（$\varepsilon$-$\delta$ / IVT-EVT / 一致连续 / Rolle-MVT）的全部必写硬前提与高频 AI 伪证陷阱。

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
