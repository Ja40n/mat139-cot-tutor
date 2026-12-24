# UTM MAT137H5 & MAT139H5 证明微积分工作室（Proof Studio）重构与题库完善设计文档

- **日期**：2026-12-23
- **目标仓库**：`mat139-cot-tutor`（基于 `v0.2.0` + `d091a38` Proof Studio 底座）
- **核心定位**：将项目从“跨学科通用证明示范”彻底聚焦为 **UTM MAT137H5（微分学证明）+ MAT139H5（积分学与级数证明）** 专属的严谨微积分证明辅导与思维蒸馏平台，并以 **MAT139 积分证明**作为第一入口主线。

---

## 1. 意图与背景（Why）

目前项目底层（`v0.2.0` + `d091a38`）已经具备成熟的 `UnitRegistry` 多单元引擎、Tab 0 典型例题/工具卡/热身小测、一键“举一反三”、自由录题与三层思维采集、以及最小修改 Diff + If-Then 补丁教学闭环。但在内容定位与证明过程支持上存在明显割裂：

1. **课程主题被稀释**：内置的 `universal_showcase` 混入了线性代数、初等数论和离散数学，偏离了用户聚焦 **UTM MAT137 + MAT139 严谨微积分证明**的最终目标。
2. **MAT139 最核心的积分板块缺失**：MAT139H5 本身是 *Integral Calculus for Mathematical Sciences*，但当前仅有一个 `mat139_series`（无穷级数）单元，且该单元 24 题尚未补齐新版 UI 所需的 `worked_examples`、`prerequisite_cards`、`mandatory_checks`、`assumptions`、`goal` 与 `skill_category`。
3. **程序本身对积分/微分证明过程的支持不够精细**：
   - `llm_client.py` 存在两处已实测的边界问题（`_LATEX_CONTROL_CMD_RE` 漏判 `\bigl`/`\ne`/`\notin` 且误伤 `\ni.e.`；`_detect_mock_strategy` 扫描学生草稿导致草稿里提到 `direct comparison` 就抢占路由），且离线模拟引擎缺乏对 Darboux、FTC、反常积分、Taylor、$\varepsilon$-$\delta$、IVT/EVT、MVT 等微积分证明题型的专属补丁与判题支持。
   - Tab 1 做题页缺乏微积分高频 LaTeX 符号快捷输入（如 `\int_a^b`, `U(f,P)`, `L(f,P)`, `\varepsilon`, `\delta`），且题目的已知条件/目标/必写前提自查尚未以不剧透的方式辅助学生规范写证明。

---

## 2. 目标、非目标与反目标

### 目标（Goals）
1. **MAT139 + MAT137 全课程分章内置单元体系（共 7 个内置单元，48 对 / 96 道配对证明题）**：
   - **MAT139H5（4 个单元，60 题，作为默认首要主线）**：
     1. `mat139_darboux`：Darboux 上下和、分划加细与可积性证明（6 对 / 12 题）
     2. `mat139_ftc_and_inequalities`：微积分基本定理（FTC I/II）、积分均值定理与积分不等式/递推证明（6 对 / 12 题）
     3. `mat139_improper_and_taylor`：反常积分敛散性判别、Taylor 余项误差界与幂级数证明（6 对 / 12 题）
     4. `mat139_series`：无穷级数收敛与发散证明（保留原有 12 对 / 24 题 ID 与题干，全面补齐新版元数据、例题与前置定理卡）
   - **MAT137H5（3 个单元，36 题，紧随 MAT139 之后）**：
     5. `mat137_logic_and_limits`：量词逻辑、归纳法、$\varepsilon$-$\delta$ 极限与夹逼定理证明（6 对 / 12 题）
     6. `mat137_continuity_and_bounds`：连续性、IVT/EVT、一致连续与上确界证明（6 对 / 12 题）
     7. `mat137_derivatives_and_mvt`：导数定义、Rolle/MVT、单调凸性与 L'Hôpital 前提证明（6 对 / 12 题）
   - 保留 `custom_intake`（自由录题 + 举一反三）和第三方单元包导入能力，但将 `universal_showcase` 移出内置单元目录，让界面聚焦于 MAT139 / MAT137 证明微积分。
2. **每道内置题达到统一的 UTM 评分严谨度与新版数据结构标准**：
   - 全部 96 题均具备平衡 `$...$` LaTeX 定界符、`reference_proof`（无跳步、无遗漏硬前提）、`valid_strategies`、`proof_methods`、`assumptions`、`goal`、`mandatory_checks`（≥2 条）、`common_misconceptions`（≥2 条）、`prerequisite_cards`（≥1 张）、`skill_category`（映射至 `META_SKILL_CATEGORIES`）、`patch_family`、`reference_status="curated"`。
   - 全部 48 道 `core` 题均配备至少 1 道 `worked_examples`（`title`、`statement_latex`、`key_idea`、`short_proof`），且每个单元的 `primer.json` 配备完整的 `definitions`、`benchmarks`、`tool_cards` 和 4 道带 `blindspot_tag` 的 `readiness_quiz`。
3. **围绕“证明过程”升级程序本身**：
   - **数据驱动的课程分组与排序**：`UnitPackMeta` 新增可选字段 `course: str = ""` 与 `display_order: int = 100`，`UnitRegistry` 按 `(display_order, unit_id)` 排序并在前端 `#unitSelect` 中按 `MAT139H5` / `MAT137H5` / `自录与导入` 分组展示，默认首屏落在 `mat139_darboux`（MAT139 积分第一章）。
   - **引擎与容错升级**：彻底修复 `llm_client.py` 中 `_LATEX_CONTROL_CMD_RE` 的漏判与英文碰撞、修复 `_detect_mock_strategy` 不再受 `student_draft` 干扰，并补全覆盖 MAT139 积分与 MAT137 微分全题型的离线模拟补丁、裁判关键词与“举一反三”生成模板。
   - **做题页证明过程体验增强**：在 Tab 1 草稿区上方增加轻量 **微积分 LaTeX 快捷输入栏**（光标处插入高频数学符号并即时刷新 KaTeX 预览），以及默认折叠的 **题设与必写前提自查卡**（展示 `assumptions`、`goal` 与 `mandatory_checks`，绝不泄露 `reference_proof`）。
   - **主导者零伪证审校手册升级**：扩充 `docs/mat139-reviewer-cheat-sheet.md`（覆盖 MAT139 积分与级数 + MAT137 微分高频 AI/学生伪证陷阱）。

### 非目标（Non-Goals）
- 不构建纯计算型不定积分刷题库（如无证明结构的复杂三角代换/有理分式求原函数计算练习）。
- 不破坏现有学生存储结构（`data/students/<id>/`）、`student_bundle.zip` / `teaching_bundle.zip` 格式或 Colab 训练流水线兼容性。
- 不引入前端构建链（保持单文件 `src/mat139_tutor/static/index.html` + KaTeX CDN 零构建运行）。
- 不改变现有的 5 标签页导航架构（例题 / 做题 / 抽检 / 精学 / 补丁本）与 A/B 盲法实验隔离机制。

### 反目标（Anti-Goals）
- **零数学错误与零伪证**：内置题库中任何一道参考证明都不能遗漏定理前提（例如积分均值定理漏连续性、FTC I 漏连续性、反常积分漏奇点拆分、MVT 漏闭区间连续/开区间可微、Darboux 漏有界性或分划定义）。
- **零 KaTeX 渲染错误**：所有题干、参考证明、例题、前置卡、热身题的 `$` 与 `{}` 必须严格成对平衡。
- **不破坏自定义导入通用能力**：虽然移除了内置的 `universal_showcase`，但 `UnitRegistry`、`problem_intake.py` 和自定义单元导入接口仍须继续支持用户自行导入任意领域的证明单元包。
- **不向做题页剧透答案**：Tab 1 的前提自查与例题辅助不得包含当前题的 `reference_proof`。

---

## 3. 架构约束与兼容性

1. **保留 `mat139_series` 历史路径与题目 ID**：
   - `data/mat139_series_bank.json` 与 `data/mat139_primer.json` 文件路径不变，`BUILTIN_SERIES_UNIT_ID = "mat139_series"` 及其 24 个 `problem_id`（`ser_core_01..12`、`ser_var_01..12`）完全保留，确保已有学生轨迹、Colab bundle 与历史测试无缝兼容。
   - `mat139_series` 的 `UnitPackMeta` 补充 `course="MAT139H5"`、`display_order=40`。
2. **新增 6 个内置单元的标准目录约定**：
   - 全部存放在 `data/units/<unit_id>/`，每个目录固定包含 `unit.json`、`primer.json`、`problems.json`，由 `UnitRegistry._scan_units_dir` 自动发现并校验：
     - `data/units/mat139_darboux/`（`display_order: 10`, `course: "MAT139H5"`, ID 前缀 `dar_core_01..06` / `dar_var_01..06`）
     - `data/units/mat139_ftc_and_inequalities/`（`display_order: 20`, `course: "MAT139H5"`, ID 前缀 `ftc_core_01..06` / `ftc_var_01..06`）
     - `data/units/mat139_improper_and_taylor/`（`display_order: 30`, `course: "MAT139H5"`, ID 前缀 `imp_core_01..06` / `imp_var_01..06`）
     - `data/units/mat137_logic_and_limits/`（`display_order: 50`, `course: "MAT137H5"`, ID 前缀 `lim_core_01..06` / `lim_var_01..06`）
     - `data/units/mat137_continuity_and_bounds/`（`display_order: 60`, `course: "MAT137H5"`, ID 前缀 `con_core_01..06` / `con_var_01..06`）
     - `data/units/mat137_derivatives_and_mvt/`（`display_order: 70`, `course: "MAT137H5"`, ID 前缀 `der_core_01..06` / `der_var_01..06`）
   - 移除 `data/units/universal_showcase/`；所有引用 `universal_showcase` 的旧测试同步迁移为针对新内置微积分单元（如 `mat139_darboux`、`mat137_logic_and_limits`）与动态导入自定义单元包（如 `group_theory_basics`）的测试。
3. **默认单元与 URL 兼容性**：
   - 后端 `/api/units` 按 `(meta.display_order, meta.unit_id)` 排序：MAT139 四单元 → MAT137 三单元 → 外部导入单元 → `custom_intake`。
   - 前端首开默认选中列表中第一个单元（即 `mat139_darboux`，MAT139 积分第一章）；后端 `GET /api/primer` 不传 `unit_id` 时保持向后兼容默认 `mat139_series`（或明确在 API 文档与测试中保持既有默认参数，避免破坏旧客户端测试，前端始终显式传 `?unit_id=<activeUnitId>`）。

---

## 4. 方案对比与最终选型（Approaches）

在头脑风暴阶段对比了三条路线：
- **方案 A（按 MAT139 章节拆单元 + 程序证明过程加固）**：结构清晰、易于扩展，但仅覆盖 MAT139，未直接落地 MAT137。
- **方案 B（去泛用化，直接落地 MAT139 + MAT137 底座）**：一步到位消除无关学科，聚焦 137/139，但需同步精校两个课程的题库。
- **方案 C（单综合积分单元 + 侧重交互改造）**：上线最快，但积分各章混在一起不利于后期按章节教学与对接 MAT137。

**用户最终选型**：采用 **方案 A 的分章模块化拆分方式与证明过程程序升级，并一次性应用于 MAT139 与 MAT137 全部核心章节**（即 A + B 的完整组合，以 MAT139 积分优先排序，同时补齐 MAT137 微分证明三单元并移除无关的线代/数论示范包）。

---

## 5. 详细设计

### 5.1 7 个内置单元的数学题库蓝图（48 对 / 96 题）

每个单元均采用 **`core`（核心采集与精学题）+ `variant`（同补丁变式迁移测验题）** 严格配对，且所有 `core` 题配备至少 1 道不与 `core`/`variant` 重复的 `worked_examples`：

#### A. MAT139H5 · 积分与级数证明（4 单元，30 对 / 60 题）

1. **`mat139_darboux`（Darboux 上下和与可积性，6 对 / 12 题）**
   - `dar_core_01 / var_01`：分划加细单调性（$P \subseteq Q \implies L(f,P) \le L(f,Q)$ 与 $U(f,Q) \le U(f,P)$；变式证对任意两分划 $P_1, P_2$ 有 $L(f, P_1) \le U(f, P_2)$）。
   - `dar_core_02 / var_02`：用 Darboux $\varepsilon$-准则从定义证明一次函数 $f(x)=2x+1$ 在 $[0,1]$ 上可积并求积分（变式：$f(x)=x^2$ 在 $[0,1]$ 上用等分划证明可积并证 $\int_0^1 x^2 dx = \frac{1}{3}$）。
   - `dar_core_03 / var_03`：经典不可积反例——Dirichlet 函数在 $[0,1]$ 上非 Darboux 可积（变式：分段有理/无理函数 $g(x)=x$ 若 $x\in\mathbb{Q}$ 否则 $0$ 在 $[0,1]$ 上不可积）。
   - `dar_core_04 / var_04`：单调函数必可积（证明 $[a,b]$ 上单调递增函数满足 Darboux $\varepsilon$-准则；变式：单调递减函数或 Lipschitz 连续函数在 $[a,b]$ 上可积）。
   - `dar_core_05 / var_05`：修改单点值不改变可积性与积分值（$f$ 在 $[0,1]$ 上仅于 $x=c$ 处为 $1$ 其余为 $0$，用 $\varepsilon$-准则证可积且积分为 $0$；变式：修改有限点或单点阶跃函数在 $[0,2]$ 上可积）。
   - `dar_core_06 / var_06`：非负连续函数积分为 $0$ 必恒为 $0$（$f \ge 0$ 连续且 $\int_a^b f = 0 \implies f \equiv 0$，反证法 + 保号性；变式：若 $f$ 连续且对一切连续 $g \ge 0$ 有 $\int_a^b fg = 0$ 或严格大于 $g$ 推积分严格不等式）。

2. **`mat139_ftc_and_inequalities`（微积分基本定理与积分不等式，6 对 / 12 题）**
   - `ftc_core_01 / var_01`：FTC Part 1 + 链式法则（设 $F(x) = \int_0^{x^2} \sin(t^2)\,dt$，严格验证被积函数连续性并用 FTC I 求 $F'(x)$；变式：上下限均含变量的 $G(x)=\int_{x}^{x^3} \frac{1}{1+t^4}\,dt$）。
   - `ftc_core_02 / var_02`：FTC Part 2 的前提陷阱与分段修复（证明为何不能直接对 $\int_{-1}^{1} \frac{1}{x^2}\,dx$ 套用 $[-1/x]_{-1}^{1}=-2$，并给出分段连续函数如 $|x-1|$ 的严谨 FTC II 推导；变式：含跳跃间断点或 $\text{sgn}(x)$ 的分段积分证明）。
   - `ftc_core_03 / var_03`：积分中值定理（MVT for Integrals）证明与推论（利用 EVT + IVT 证明若 $f$ 在 $[a,b]$ 连续则 $\exists c\in[a,b]$ 使 $\int_a^b f = f(c)(b-a)$；变式：加权积分中值定理，给定连续 $f$ 与非负连续 $g$ 证 $\exists c$ 使 $\int_a^b fg = f(c)\int_a^b g$）。
   - `ftc_core_04 / var_04`：积分单调性与估计不等式（证明 $\frac{1}{2} \le \int_0^1 \frac{dx}{1+x^2} \le 1$ 或 $\int_0^1 e^{-x^2}\,dx$ 双向界；变式：三角不等式 $|\int_a^b f(x)\,dx| \le \int_a^b |f(x)|\,dx$ 的严谨证明）。
   - `ftc_core_05 / var_05`：对称性与换元恒等式证明（证明奇/偶函数对称区间积分或 King's Property $\int_a^b f(x)\,dx = \int_a^b f(a+b-x)\,dx$ 并应用于 $\int_0^{\pi/2} \frac{\sin x}{\sin x + \cos x}\,dx$；变式：证明周期函数任意长度为 $T$ 的区间积分相等）。
   - `ftc_core_06 / var_06`：分部积分递推公式与 Cauchy-Schwarz 积分不等式（用分部积分严格证明 $I_n = \int_0^{\pi/2} \sin^n x\,dx$ 递推式 $I_n = \frac{n-1}{n} I_{n-2}$ 并注明 $n \ge 2$；变式：用二次判别式证明积分版 Cauchy-Schwarz 不等式 $\left(\int_a^b fg\right)^2 \le \left(\int_a^b f^2\right)\left(\int_a^b g^2\right)$）。

3. **`mat139_improper_and_taylor`（反常积分与 Taylor 余项/幂级数，6 对 / 12 题）**
   - `imp_core_01 / var_01`：Type I 反常积分定义与 $p$-积分标尺（严格按极限定义证明 $\int_1^\infty \frac{1}{x^p}\,dx$ 当且仅当 $p > 1$ 时收敛，必须单独讨论 $p=1$；变式：Type II 反常积分 $\int_0^1 \frac{1}{x^p}\,dx$ 当且仅当 $p < 1$ 时收敛）。
   - `imp_core_02 / var_02`：内部奇点拆分陷阱（严格判断 $\int_{-1}^{1} \frac{1}{x}\,dx$ 与 $\int_{-1}^{1} \frac{1}{x^{2/3}}\,dx$ 的敛散性，显式拆分 $0$ 左右双侧独立极限，反驳柯西主值误用；变式：判断 $\int_0^2 \frac{1}{(x-1)^2}\,dx$ 发散）。
   - `imp_core_03 / var_03`：反常积分直接比较判别法（证明 $\int_1^\infty e^{-x^2}\,dx$ 收敛，验证 $x \ge 1 \implies x^2 \ge x$ 与非负连续性；变式：证明 $\int_0^\infty \frac{1}{1+x^3}\,dx$ 收敛，拆分 $[0,1]$ 与 $[1,\infty)$）。
   - `imp_core_04 / var_04`：反常积分极限比较判别法与绝对收敛（证明 $\int_1^\infty \frac{1}{\sqrt{x^3+x}}\,dx$ 收敛或 $\int_2^\infty \frac{dx}{\sqrt{x^2-1}}$ 发散；变式：证明震荡反常积分 $\int_1^\infty \frac{\sin x}{x^2}\,dx$ 收敛，走绝对收敛 + 比较判别）。
   - `imp_core_05 / var_05`：Taylor 定理 Lagrange 余项误差界证明（用 Lagrange 余项严格证明对所有 $x \ge 0$ 有 $|\sin x - (x - \frac{x^3}{6})| \le \frac{|x|^5}{120}$；变式：用 Taylor 余项证明 $e^x > 1 + x + \frac{x^2}{2}$ 对所有 $x > 0$ 成立，或估算 $|\cos x - (1 - \frac{x^2}{2})| \le \frac{x^4}{24}$）。
   - `imp_core_06 / var_06`：幂级数收敛域与端点严谨判别（严格求 $\sum_{n=1}^{\infty} \frac{(x-2)^n}{n \cdot 3^n}$ 的收敛半径与收敛区间，显式单独检验两个端点 $x=-1$ 和 $x=5$；变式：求 $\sum_{n=1}^{\infty} \frac{(-1)^n (x+1)^n}{\sqrt{n}\, 2^n}$ 的收敛区间并检验两端点）。

4. **`mat139_series`（无穷级数收敛与发散，保留 12 对 / 24 题并全面补全字段）**
   - 保持现有 `ser_core_01..12` 与 `ser_var_01..12` 的题干与参考证明不变。
   - 为全部 24 题补齐：`unit_id="mat139_series"`、`domain="MAT139H5 · Infinite Series"`、`proof_methods`、`assumptions`、`goal`、`mandatory_checks`、`prerequisite_cards`、`skill_category`；为全部 12 道 `core` 题补充各 1 道不同系数的 `worked_examples`。

#### B. MAT137H5 · 微分与极限证明（3 单元，18 对 / 36 题）

5. **`mat137_logic_and_limits`（量词、归纳与极限证明，6 对 / 12 题）**
   - `lim_core_01 / var_01`：线性函数的 $\varepsilon$-$\delta$ 极限证明（$\lim_{x\to 2}(3x-1)=5$；变式：$\lim_{x\to -1}(4x+7)=3$）。
   - `lim_core_02 / var_02`：非线性函数的 $\varepsilon$-$\delta$ 极限与 $\delta=\min\{1,\dots\}$ 技巧（$\lim_{x\to 3} x^2 = 9$；变式：$\lim_{x\to 2} \frac{1}{x} = \frac{1}{2}$，处理分母下界 $|x| > 1$）。
   - `lim_core_03 / var_03`：极限不存在的严格证明（证明 $\lim_{x\to 0} \sin(1/x)$ 不存在，构造两列收敛到 $0$ 但函数值趋于不同极限的序列；变式：证明 $\lim_{x\to 0} \frac{|x|}{x}$ 不存在，用 $\varepsilon = \frac{1}{2}$ 反证）。
   - `lim_core_04 / var_04`：夹逼定理（Squeeze Theorem）严谨证明（$\lim_{x\to 0} x^2 \cos(1/x) = 0$，显式验证 $x\neq 0$ 与双边不等式；变式：$\lim_{x\to 0} x \sin(1/x^2) = 0$）。
   - `lim_core_05 / var_05`：无穷极限 / 序列 $\varepsilon$-$N$ 与单调有界定理（用 $\varepsilon$-$N$ 证 $\lim_{n\to\infty} \frac{2n+1}{n+3}=2$；变式：证明递推序列 $a_1=1, a_{n+1}=\sqrt{2+a_n}$ 单调递增且有上界 $2$，从而收敛并求极限）。
   - `lim_core_06 / var_06`：数学归纳法与非 1 起点边界（证明对所有整数 $n \ge 4$ 有 $2^n < n!$；变式：证明对所有 $n \ge 1$ 的 Bernoulli 不等式 $(1+x)^n \ge 1+nx$ 对 $x > -1$）。

6. **`mat137_continuity_and_bounds`（连续性、IVT/EVT、一致连续与上确界，6 对 / 12 题）**
   - `con_core_01 / var_01`：$\varepsilon$-$\delta$ 证明连续性与间断性（证明 $f(x)=\sqrt{x}$ 在 $x=a>0$ 处连续，利用分子有理化；变式：证明分段函数在 $x=0$ 处不连续）。
   - `con_core_02 / var_02`：IVT 存在性证明——不动点定理（设 $f:[0,1]\to[0,1]$ 连续，构造 $g(x)=f(x)-x$ 用 IVT 证存在 $c\in[0,1]$ 使 $f(c)=c$；变式：证明 $\cos x = x$ 在 $[0, \pi/2]$ 内至少有一实根）。
   - `con_core_03 / var_03`：EVT（极值定理）与闭区间有界性（证明闭区间 $[a,b]$ 上严格正的连续函数存在 $\delta>0$ 使 $f(x)\ge\delta$ 对一切 $x\in[a,b]$ 成立，并说明为何开区间 $(0,1)$ 失败；变式：证明连续函数在 $[a,b]$ 上满足 $\int$ 或最大值存在推论——如 $f$ 连续且 $\lim_{|x|\to\infty} f(x)=+\infty$ 必在 $\mathbb{R}$ 上取到全局最小值）。
   - `con_core_04 / var_04`：一致连续证明（证明 $L$-Lipschitz 函数在 $\mathbb{R}$ 上一致连续，取 $\delta=\frac{\varepsilon}{L+1}$ 兼容 $L=0$；变式：证明 $f(x)=\sqrt{x}$ 在 $[0,\infty)$ 上一致连续，利用 $|\sqrt{x}-\sqrt{y}| \le \sqrt{|x-y|}$）。
   - `con_core_05 / var_05`：非一致连续反证（证明 $f(x)=x^2$ 在 $\mathbb{R}$ 上不一致连续，构造 $x_n=n, y_n=n+\frac{1}{n}$；变式：证明 $f(x)=\frac{1}{x}$ 在 $(0,1)$ 上不一致连续）。
   - `con_core_06 / var_06`：上确界 $\varepsilon$-刻画证明（证明若 $A, B \subset \mathbb{R}$ 非空有上界，则 $\sup(A+B) = \sup A + \sup B$；变式：证明 $\sup\{1 - \frac{1}{n} : n \in \mathbb{Z}^+\} = 1$，验证上界与最小上界两步）。

7. **`mat137_derivatives_and_mvt`（导数定义、Rolle/MVT 与单调凸性，6 对 / 12 题）**
   - `der_core_01 / var_01`：可微必连续与反例（用差商定义严格证明若 $f$ 在 $a$ 处可微则必在 $a$ 处连续；变式：用左右导数证明 $f(x)=|x|$ 在 $0$ 处连续但不可微）。
   - `der_core_02 / var_02`：IVT + Rolle 定理证明“有且仅有一个实根”（$x^3 + 3x - 2 = 0$；变式：$e^x + 2x = 0$ 有且仅有一个实根）。
   - `der_core_03 / var_03`：MVT 证明经典不等式（证明对所有 $x, y \in \mathbb{R}$ 有 $|\sin x - \sin y| \le |x - y|$，显式处理 $x=y$ 情形；变式：用 MVT 证明对所有 $x > 0$ 有 $\frac{x}{1+x} < \ln(1+x) < x$）。
   - `der_core_04 / var_04`：零导数恒等定理与区间连通性前提（用 MVT 证明若 $f'(x)=0$ 在区间 $I$ 上恒成立则 $f$ 为常函数；变式：用导数为 $0$ 证恒等式 $\arctan(x) + \arctan(1/x) = \frac{\pi}{2}$ 对 $x > 0$ 成立，并指出 $x < 0$ 为 $-\frac{\pi}{2}$）。
   - `der_core_05 / var_05`：由导数符号推导单调性与不等式（利用 $f'(x) > 0$ 与 MVT 证明 $e^x \ge 1 + x$ 且仅在 $x=0$ 取等；变式：证明若 $f''(x) \ge 0$ 则切线位于曲线下方 $f(x) \ge f(a) + f'(a)(x-a)$）。
   - `der_core_06 / var_06`：导函数介值性 / L'Hôpital 前提陷阱与局部极值（构造并证明满足 $f'(0)=0$ 但 $x=0$ 非极值点，以及用差商证明 Fermat 局部极值定理 $f'(c)=0$；变式：证明在 $\lim_{x\to\infty} \frac{x + \sin x}{x}$ 中 L'Hôpital 规则因导数比极限不存在而失效，但原极限存在为 $1$）。

---

### 5.2 数据模型与 `UnitRegistry` 改动

1. **`schemas.py`**：
   - `UnitPackMeta` 增加两个可选字段（完全向后兼容）：
     ```python
     course: str = ""
     display_order: int = 100
     ```
2. **`unit_registry.py`**：
   - `_series_meta()` 补充 `course="MAT139H5"`, `display_order=40`，`title="MAT139 · 4. 无穷级数收敛与发散证明"`，`domain="MAT139H5 · Infinite Series"`。
   - `_ordered_unit_ids()` 改为：
     - 内置单元统一按 `(meta.display_order, meta.unit_id)` 升序排列（于是顺序天然为 `mat139_darboux` (10) → `mat139_ftc_and_inequalities` (20) → `mat139_improper_and_taylor` (30) → `mat139_series` (40) → `mat137_logic_and_limits` (50) → `mat137_continuity_and_bounds` (60) → `mat137_derivatives_and_mvt` (70)）；
     - 其次按 `unit_id` 排列外部导入单元包；
     - 最后为 `custom_intake`。
   - `list_units()` 输出中补充 `"course": meta.course` 与 `"display_order": meta.display_order`。
   - `app.py` 的 `GET /api/status` 返回 `"default_unit_id"` 为按 `display_order` 排序后的首个内置单元（存在 `mat139_darboux` 时为 `"mat139_darboux"`，否则回退 `BUILTIN_SERIES_UNIT_ID`），同时保持 `"problem_count"` / `"core_count"` 为该默认单元或历史兼容计数（实现时确保 `test_app_api.py` 与 `test_universal_api_and_ui.py` 断言与新语义一致），`total_problem_count` 返回全部单元总题数。`GET /api/primer` 不传 `unit_id` 时继续默认返回 `mat139_series` 保持 API 向后兼容；前端始终显式传 `?unit_id=<activeUnitId>`。

---

### 5.3 推理引擎与离线模拟程序升级（`llm_client.py` & `problem_intake.py`）

1. **修复 `_LATEX_CONTROL_CMD_RE`**（沿用已实测 17/17 通过的精确正则）：
   - 覆盖 `\bigl`/`\bigr`/`\boldsymbol`/`\ne`/`\notin`/`\nexists`/`\textstyle` 等命令；
   - `bf/rm/nu/to/tan/ne` 仅在后跟数学记号时转义，移除易冲突的 `ni`，杜绝误伤 `\nStep`、`\ni.e.`、`\tan example`。
2. **重构 `_detect_mock_strategy` 与微积分全题型离线模拟引擎**：
   - 策略识别严格解析 JSON，**仅检查 `problem` / `latex_statement`、`reference_proof`、`valid_strategies`、`domain`**，彻底忽略 `student_draft`，避免草稿词汇劫持路由。
   - 补齐 10+ 微积分专属策略分支的 `minimal-edit repair` 与 `thinking_diff / if_then_patch / cloze` 模板：
     - `darboux_integrability`（上下和、分划加细、$\varepsilon$-准则）
     - `ftc_antiderivative`（FTC I/II 连续性前提与链式法则）
     - `integral_inequality`（积分中值定理、单调性、Cauchy-Schwarz、对称换元）
     - `improper_integral`（反常积分极限定义、内部奇点拆分、比较判别）
     - `taylor_remainder`（Taylor Lagrange 余项界与幂级数端点检验）
     - `epsilon_delta`（量词顺序与 $\delta=\min\{1,\dots\}$ 控界）
     - `continuity_ivt_evt`（IVT/EVT 闭区间连续前提、一致连续与上确界）
     - `mvt_rolle`（Rolle/MVT 闭连续开可微前提与唯一实根拆分）
     - `induction_and_sequence`（非 1 起点归纳与单调有界序列）
     - 原有 7 个级数分支（修正 `dct_oscillation` 与 `dct_lower_bound` 优先级，确保 12 道级数题全部精准命中）。
   - 扩充 `OfflineMockLLMClient` 裁判关键词表（加入 `darboux`, `partition`, `upper sum`, `lower sum`, `ftc`, `fundamental theorem`, `improper`, `taylor`, `remainder`, `lagrange`, `continuity`, `ivt`, `evt`, `uniform`, `lipschitz`, `supremum`, `mvt`, `rolle`, `分划`, `上下和`, `可积`, `反常积分`, `余项`, `连续`, `一致连续`, `中值定理` 等）。
   - 同步更新 `_infer_mock_domain_and_skill` 和 `generate_similar_problem` 离线回退，能根据微积分题干精准归类为 `MAT139H5 · Integral Calculus` / `MAT137H5 · Differential Calculus` 并生成合理的同类微积分变式。

---

### 5.4 前端 Proof Studio 证明过程体验增强（`index.html`）

1. **品牌与导航定位**：
   - 页面标题与顶栏定位为 `UTM MAT137 / MAT139 · Proof Studio`（保持极简视觉风格与现有奶龙图标）。
   - `#unitSelect` 使用 `<optgroup>` 按课程清晰分组：
     - `MAT139H5 · 积分与级数证明`（4 单元）
     - `MAT137H5 · 微分与极限证明`（3 单元）
     - `自由录题与导入单元`（`custom_intake` 及外部导入包）
   - 首次打开由 `init()` 读取 `/api/status` 返回的 `default_unit_id`（即 `mat139_darboux`，不再在前端硬编码 `mat139_series`；若 URL 带 `?unit=` 且合法则优先选中）。
2. **Tab 1（做题页）微积分证明过程辅助**：
   - **LaTeX 快捷符号栏**：在 `#workPanelText` 内的 `#draftText` 上方放一排轻量 chip 按钮（`\int_a^b`, `U(f,P)`, `L(f,P)`, `\sum_{n=1}^{\infty}`, `\lim_{x \to a}`, `\varepsilon`, `\delta`, `\forall`, `\exists`, `\le`, `\ge`, `\implies`, `\frac{}{}`），点击在光标处插入文本并触发 `#draftPreview` 实时 KaTeX 渲染和草稿追踪。
   - **复用并完善现有 `#problemMetaDetails`（前提与目标折叠卡）**：确保全部 7 个内置单元（含补全后的 `mat139_series`）都能在 Tab 1 展示 `assumptions`（已知条件）、`goal`（待证目标）与 `mandatory_checks`（必写前提自查），且绝不泄露 `reference_proof`。
3. **Tab 0（例题页）升级为“真例题不剧透练习题”**：
   - 修改 `renderPrimerExamples()`：对于内置单元，当核心题配备了 `worked_examples` 时，优先展示每道核心题专属的**同构示范例题**（`title`、`statement_latex`、`key_idea`、`short_proof`），并配「去做对应练习题」按钮跳到该 `core` 题——不再直接把 `core` 题本身的 `reference_proof` 剧透在 Tab 0；仅当某外部导入单元未提供 `worked_examples` 时回退旧逻辑。
   - 7 个内置单元均自带丰富 `worked_examples` 与完整 `primer.json`，保证切换任意单元后，“典型例题 / 概念与工具 / 热身”三个子页都有高质量内容且 0 KaTeX 报错。
4. **审校手册升级**：
   - 扩充 `docs/mat139-reviewer-cheat-sheet.md`，新增 MAT139 积分（Darboux / FTC / 反常积分 / Taylor）与 MAT137 微分（$\varepsilon$-$\delta$ / IVT-EVT / 一致连续 / Rolle-MVT）的必写硬前提速查表与高频伪证陷阱清单。

---

## 6. 留给实施者的自主决定项（Left to the Builder）

- 96 道题的具体函数系数与例题措辞（须满足：100% 数学严谨、无跳步、所有 `$` 与 `{}` 平衡、每对 `core`/`variant` 共享同一核心补丁思维但不同表达式）。
- LaTeX 快捷符号栏的具体视觉间距、换行样式与移动端收起细节。
- 测试文件的拆分组织（例如新增 `tests/test_mat137_139_curriculum_bank.py` 校验 7 个单元 96 题的 schema、配对、LaTeX 平衡、策略路由与前端 `<optgroup>` / 快捷栏，同时更新原有引用 `universal_showcase` 的断言）。
- 打包新的 `dist/` 发布包与 Release Notes（如需要）。
