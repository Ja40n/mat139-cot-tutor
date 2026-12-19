# 通用数学证明思维蒸馏引擎（Universal Math Proof Engine）设计文档

> **文档状态**：最终定稿（已通过构建者审查，待用户审阅批准）  
> **目标基线**：`mat139-cot-tutor` `v0.1.3`（65 项全绿测试基线）  
> **核心定位**：将现有的 UTM MAT139H5 无穷级数专用思维蒸馏实验平台，演进为**泛用优先、领域无关的通用数学证明思维蒸馏引擎**，覆盖任意大学/高阶数学分支的证明题，并 100% 向后兼容既有 MAT139 受控 A/B 实验数据与 API。

---

## 1. 意图与背景（Intent & Why）

当前 `v0.1.3` 已跑通一套扎实的五段式学习闭环（Tab 0 零基础起跑线 → Tab 1 草稿/画板/卡点追问/微探针 → Tab 2 抽检/BYO-Chat/Colab 导出导入 → Tab 3 最小修改 Diff/If-Then 补丁/遮罩回填/变体迁移 → Tab 4 补丁本与 A/B 实验报表）。然而，当前实现将“UTM MAT139H5 无穷级数收敛/发散证明”硬编码进了以下关键环节：

1. `schemas.py`：`ProofProblem.answer_type` 锁死为级数四枚举（`converges/diverges/conditional/absolute`），缺少学科、已知条件、待证目标、必检逻辑前提与单题前置定理卡片字段。
2. `app.py`：启动时只加载单个固定题库文件（`data/mat139_series_bank.json`）与单份起跑线文件（`data/mat139_primer.json`），不支持切换数学单元，也不支持学生/老师录入任意陌生数学证明题。
3. 提示词与裁判层（`capture_service.py`、`judge_and_augment.py`、`teaching_service.py`、`byo_chat.py`、`colab_pipeline.py`、`llm_client.py`）：硬编码了“无穷级数”、“正项/单调性/不等号方向”、“Prove convergence or divergence”以及面向级数题的离线关键词策略。

用户希望系统下一步能够**适配所有数学证明题**，并且明确提出两个最高优先级诉求：
- **混合形态**：既保留结构化的内置证明单元包（用于零基础系统学习与受控 A/B 实验），又支持随时粘贴或拍照录入**任意陌生数学证明题**；
- **泛用性优先**：引擎本身不能依赖针对少数固定课程的手工特判，必须做到**任何未预设过的数学分支（微积分、线性代数、离散数学、数论、实分析、抽象代数、拓扑、组合、概率论等）的证明题进入后，都能无缝完成全闭环**。

---

## 2. 目标、非目标与反目标

### 目标（Goals）
1. **领域无关的证明契约（Universal Proof Contract）**：用结构化契约描述任意数学证明题的学科、已知前提、证明目标、开放式证明技法、专属必检逻辑前提清单（`mandatory_checks`）、常见伪证陷阱与单题前置定理卡片；后端所有推理、判题、追问、修复、Diff、BYO-Chat、Colab 训练与离线模拟均由契约动态驱动。
2. **一等公民级“自由录题 / 拍照录题”流水线（Universal Problem Intake）**：支持文字/LaTeX 粘贴、图片/截图 OCR 识题、以及零 API 的 BYO-Chat 建题；自动生成单题迷你起跑线（前置定义/定理卡片）、专属防伪证清单、双路复核参考证明以及同构近迁移配对变体题。
3. **可插拔多单元包体系（Unit Packs）**：支持内置多单元切换、自定义单元包 JSON/ZIP 导入导出；内置 1 号单元（现有 MAT139 级数 24 题无缝迁移）+ 2 号跨领域泛用验证单元（覆盖微积分 $\varepsilon$-$\delta$/中值定理、线性代数、数学归纳/反证、初等数论与实分析）+ 自动管理的 `custom_intake` 自由录题单元。
4. **跨分支通用的“证明元技能补丁库”**：补丁支持按跨学科元技能（如量词顺序、前提核验、放缩方向、归纳边界、反证/逆否、定义展开等）与所属单元双维度归类筛选。
5. **跨单元/自定义题的 Colab 全链路打通**：导出 `student_bundle.zip` 时自动附带学生所做题目的完整契约快照（`problems_snapshot.json`），使 Colab Notebook 无需硬编码本地题库即可对任意自定义新题或跨单元混合题完成 QLoRA + DPO 训练。
6. **100% 向后兼容**：保留 Python 包名 `mat139_tutor`、现有类名 `ProofProblem`、现有全部 REST 端点路径与行为、以及现有 65 项自动化测试全绿。

### 非目标（Non-goals）
- 不接入 Lean 4 / Coq / Isabelle / SymPy 等重型形式化编译或符号证明引擎（见第 3 节方案权衡）。
- 本次不扩展到非数学学科（如代码执行沙箱、物理实验报告、文科主观题）。
- 不做多用户账号体系或云端数据库改造，继续保持本地单机零运维 JSON/ZIP 存储架构。

### 反目标（Anti-goals）
- **绝不因泛用而放松防伪证底线**：无人工参考答案的自由录入新题，绝不能伪装成“权威标准答案”直接放行；必须经过独立的“生成 + 挑刺复核”双路校验，强制标为 `ai_generated_unverified`，并在 Tab 2 审核页以醒目警告提示主导者核验或在线修订。
- **绝不破坏既有受控实验效度与盲法**：只读 GET 仍绝不创建幽灵学生目录；Tab 2 驳回的伪证（`rejected_fallacy`）在 Tab 3 仍严格返回 `403`；对照组盲法隔离与首次/最终通过率及增量耗时累加口径保持不变。

---

## 3. 架构方案对比（Approaches）

在确定设计前，评估了三种架构路线：

| 方案 | 核心做法 | 主要权衡 | 结论 |
| :--- | :--- | :--- | :---: |
| **方案 A（泛用优先版）：通用证明单元引擎 + 动态证明契约（Proof Contract）** | 引擎彻底领域无关，每道题通过 `Proof Contract` 动态提供 `assumptions / goal / mandatory_checks / prerequisite_cards`；将“自由录题/拍题合成器”升格为一等公民，并与可插拔多单元包体系融合；Colab 通过 `problems_snapshot.json` 泛化训练。 | 零重型依赖，100% 兼容现有 MAT139 实验与 65 项测试；极冷门研究生级证明的严谨性仍依赖强模型双路挑刺 + Tab 2 人工把关。 | **采用（用户确认）** |
| **方案 B：方案 A + Lean 4 / SymPy 形式化机器验证** | 尝试将自然语言证明草稿自动翻译为 Lean 4 代码编译，追求机器级 100% 零伪证。 | Lean 4 + Mathlib 环境极其沉重（数 GB）；自然语言自动形式化成功率低，极易误杀正确思路且显著拖慢交互，反而不利于泛用。 | 舍弃 |
| **方案 C：扁平化纯自由单题流（放弃单元包）** | 取消结构化单元包与章节热身，所有题目扁平放入单一自由池，每题临时现算小抄与判题。 | 改动略小，但破坏已成熟的 Tab 0 零基础起跑线、开卷埋点与 A/B 对照实验体系，且不利于补丁系统化沉淀。 | 舍弃 |

---

## 4. 核心数据模型与证明契约（Schemas & Storage）

### 4.1 通用证明契约（升级 `ProofProblem`，100% 兼容旧 JSON）

在 `src/mat139_tutor/schemas.py` 中新增 `PrerequisiteCard`、`UnitPackMeta`、`UnitPack`，并向后兼容地扩展 `ProofProblem`、`IfThenPatch`、`ReadinessAttempt` 与 `TeachingItem`：

```python
class PrerequisiteCard(BaseModel):
    card_id: str
    title: str
    kind: Literal["definition", "theorem", "technique", "benchmark"] = "theorem"
    statement_latex: str
    when_to_use: str = ""
    mandatory_hypotheses: list[str] = Field(default_factory=list)
    common_trap: str = ""
```

`ProofProblem` 保留全部既有必填/可选字段，仅放宽 `answer_type` 类型并追加带默认值的泛用字段（旧 `data/mat139_series_bank.json` 零改动即可直接通过校验）：

| 字段名 | 类型与默认值 | 说明 |
| :--- | :--- | :--- |
| `unit_id` | `str = "mat139_series"` | 所属单元包 ID（自定义录入默认为 `"custom_intake"`） |
| `domain` | `str = "Calculus / Infinite Series"` | 自由文本数学分支，如 `"Real Analysis"`, `"Linear Algebra"`, `"Number Theory"` |
| `answer_type` | `str = "proof"` | 放宽原四枚举为开放字符串，完全兼容 `"converges"` / `"diverges"` / `"conditional"` / `"absolute"` 及 `"proof"` / `"disproof"` / `"iff"` / `"existence"` / `"uniqueness"` 等 |
| `proof_methods` | `list[str] = []` | 开放式证明技法标签（如 `["contradiction", "induction", "epsilon_delta", "bijection"]`）；为空时自动回退使用 `valid_strategies` |
| `assumptions` | `list[str] = []` | 题干已知前提条件列表（用于追问与防漏条件核验） |
| `goal` | `str = ""` | 待证结论（如 `"Show that f is uniformly continuous on [a, b]"`） |
| `mandatory_checks` | `list[str] = []` | **防伪证核心**：该题专属的 2–5 条必检逻辑前提/易错步骤，动态注入两段式裁判、最小修改修复器、BYO-Chat 和 Colab |
| `prerequisite_cards` | `list[PrerequisiteCard] = []` | 单题自带迷你起跑线卡片；在 Tab 0 自由模式与 Tab 1 开卷工具箱中展示 |
| `reference_status` | `Literal["curated", "user_provided", "ai_generated_unverified", "ai_verified_by_human"] = "curated"` | 参考证明来源与人工审核状态 |
| `critic_warnings` | `list[str] = []` | 双路挑刺（Adversarial Critic）复核后仍残留的疑点或注意项，透传至 Tab 2 与 Tab 3 警示条 |
| `skill_category` | `str = ""` | 跨学科证明元技能大类 ID（见 4.3 节） |
| `source` | `Literal["builtin", "custom_intake", "imported_pack"] = "builtin"` | 题目来源标记 |
| `created_by_student_id` | `str | None = None` | 自由录题时的录入者标识（仅元信息记录，绝不触发创建学生目录） |

### 4.2 关联模型向后兼容扩展

- `IfThenPatch` 新增可选字段：`skill_category: str = "general_proof_strategy"`、`unit_id: str = ""`。
- `TeachingItem` 新增可选字段：`unit_id: str = ""`、`domain: str = ""`、`reference_status: str = "curated"`。
- `ReadinessAttempt` 新增可选字段：`unit_id: str = "mat139_series"`。
  - **存储兼容规则（设计决策）**：`unit_id == "mat139_series"` 继续读写 `data/students/<sid>/readiness.json`（100% 兼容旧路径与旧测试）；其他单元读写 `data/students/<sid>/readiness_<unit_id>.json`。
- `StudentBundleManifest` 新增可选字段：`bundle_version: str = "2.0"`、`included_problem_ids: list[str] = Field(default_factory=list)`；旧 `"1.0"` 导出包依然可正常导入。

### 4.3 跨学科证明元技能分类法（Meta-Skill Taxonomy）

在 `schemas.py` 中提供推荐的标准元技能常量字典 `META_SKILL_CATEGORIES`（UI 用于中文名称展示与筛选，但字段保持开放 `str`，允许未知标签归入自定义展示）：

1. `quantifier_and_order` — 量词顺序与构造依赖（如 $\forall\varepsilon\exists\delta$、$\exists N\forall n\ge N$）
2. `hypothesis_verification` — 定理硬前提显式核验（正项性、连续/可导、满射前提、非零条件）
3. `inequality_and_bounds` — 放缩构造与不等号方向控制
4. `induction_and_recursion` — 数学归纳基础、归纳假设与边界跃迁
5. `contradiction_and_contrapositive` — 反证法假设与逆否命题转换
6. `structure_and_definitions` — 定义展开与代数/空间结构推导（线性无关、同态、整除、集合包含）
7. `existence_and_uniqueness` — 存在性构造与唯一性拆分（含双射的单射/满射拆分）
8. `general_proof_strategy` — 通用证明策略与起手直觉

### 4.4 单元包目录结构与存储（`UnitRegistry`）

新增 `src/mat139_tutor/unit_registry.py` 统一管理所有单元包与自由录入题，替代原先 `app.py` 内部静态的 `bank_by_id` 字典：

```text
data/
├── mat139_series_bank.json          # 保留原路径不变（作为 mat139_series 单元权威源，兼容所有旧测试）
├── mat139_primer.json               # 保留原路径不变
├── units/
│   ├── universal_showcase/          # 内置 2 号单元：跨领域泛用验证包（微积分/线代/离散/数论实分析）
│   │   ├── unit.json                # UnitPackMeta（unit_id, title, domain, description, default_checks）
│   │   ├── primer.json              # 跨分支通用证明起跑线（4 组核心框架定义 + 6 张通用证明技法卡 + 4 道通用热身题）
│   │   └── problems.json            # 16 题（8 Core + 8 配对 Variant，覆盖 4 大数学分支）
│   └── <imported_unit_id>/          # 通过 /api/units/import 导入的自定义单元包
└── custom_problems/
    └── custom_bank.json             # 自由录题 / 拍题工坊持久化的题目（unit_id = "custom_intake"）
```

- **向后兼容构造规则（设计决策）**：当 `create_app(data_dir=tmp_path, bank_path=..., primer_path=...)` 传入自定义 `bank_path` / `primer_path`（如现有 65 项测试场景）时，`UnitRegistry` 自动以该路径作为 `mat139_series` 单元源，并将自定义题与导入单元持久化到 `resolved_data_dir` 下，确保测试完全隔离、绝不污染真实仓库目录。
- **全局 `problem_id` 唯一性校验**：导入单元包或自由录题时，`UnitRegistry` 校验新 `problem_id` 符合 `^[A-Za-z0-9_-]{1,64}$` 且不与已有内置题目冲突；自由录题自动生成 `custom_<8位随机hex>_core` 与 `custom_<8位随机hex>_var` 成对 ID。
- **反幽灵学生保证**：录入自定义题目、切换单元、读取单元起跑线或查看题目列表，均**只读写 `UnitRegistry`（全局目录）**，绝不调用 `StudentStorage._student_dir(..., create=True)`。

---

## 5. 核心泛用流水线设计

### 5.1 任意新题录入与合成流水线（`src/mat139_tutor/problem_intake.py`）

新增独立模块 `problem_intake.py`，提供三类入口：

1. **`ocr_problem_statement(image_data_url, llm)`**
   - 通用数学题干视觉识别：从照片/截图中提取干净的中文/英文 + 规范 `$...$` LaTeX 题干，不限定任何学科；若图片包含参考解答一并尝试分离提取。
2. **`synthesize_custom_problem(latex_statement, llm, *, reference_proof=None, domain_hint="", title_hint="", unit_id="custom_intake", created_by_student_id=None)`**
   - 输入任意一道数学证明题干（及可选参考解答），执行 4 步通用合成：
     1. **契约与迷你起跑线解析**：调用强模型解析 `title`、`domain`、`assumptions`、`goal`、`proof_methods`、`valid_strategies`、`mandatory_checks`（2–5 条）、`common_misconceptions`、`skill_category` 以及 2–4 张 `prerequisite_cards`（单题专属前置定义与定理卡片）。
     2. **参考证明双路防伪证校验**：
        - 若用户传入了非空 `reference_proof` → `reference_status = "user_provided"`，直接采用并请模型补充其隐含必检前提。
        - 若用户未提供参考解答 → Step 2a 由强模型生成分步参考证明；Step 2b 启动独立 **Adversarial Critic（挑刺复核）** 提示词，专查量词顺序、隐含前提、循环论证、边界情况（如 $n=0$、空集、零向量、除零）；若 Critic 发现缺陷，触发一次定向修订重写；若重写后 Critic 仍有残留疑点，**不粗暴 422 拒收**（仅空文本/明显非数学证明题返回 422），而是将残留疑点写入 `critic_warnings`，最终仍强制落盘为 `reference_status = "ai_generated_unverified"`。
     3. **同构近迁移配对变体题合成**：基于核心证明内核与相同的 `mandatory_checks`，自动生成一道更换对象、参数或表象条件的配对变体题（`role="variant"`, `paired_core_id=core.problem_id`），同样附带参考证明与相同 `reference_status`。
     4. **LaTeX 定界符安全检查**：检查生成题干与参考证明的 `$` 奇偶平衡，若不平衡自动清理或做安全兜底，确保前端 KaTeX 零 `.katex-error` 崩溃。
   - **离线模拟模式回退**：在 `OfflineMockLLMClient` 下，合成器能根据输入题干文本（即使是一道全新数论/线代/微积分题）确定性地生成结构完整的 `core` + `variant` + 2 张通用 `prerequisite_cards` + 通用 `mandatory_checks`，支持无 API Key 本地全流程演练与自动化测试。
3. **BYO-Chat 零 API 自由录题**
   - `build_byo_intake_prompt(latex_statement, reference_proof=None, domain_hint="")`：生成一段可直接复制给网页版 ChatGPT / Gemini 的结构化建题提示词。
   - `import_byo_intake_json(raw_json, latex_statement, ...)`：复用意图宽容的 `parse_json_payload` 解析粘贴回来的 JSON，自动装配成对的 `core` + `variant` 并持久化入库。

### 5.2 领域无关的提示词、两段式裁判与离线模拟升级

对现有核心服务做全面去硬编码（Domain-Agnostic Refactor）：

- **`capture_service.py`**：
  - `transcribe_scratchpad_image`、`generate_cued_recall_questions`、`generate_micro_probes`、`distill_student_profile` 全部改为从 `problem.domain`、`problem.assumptions`、`problem.goal`、`problem.proof_methods`、`problem.mandatory_checks` 动态构建提示词；空草稿兜底追问改为通用数学证明措辞（如“看到这道证明题的第一眼，你打算从哪条定义或哪个已知条件切入？”）。
- **`judge_and_augment.py`**：
  - `evaluate_proof_two_stage` 的 `fast_system` 改为通用数学证明快速初筛；`strong_system` 动态注入当前题目的 `domain`、`assumptions`、`goal`、`mandatory_checks` 与 `common_misconceptions`，并显式声明**接受任何数学等价且每步严谨的合法证明路径**（不因思路与参考证明不同而误判，但严厉拦截跳步、循环论证、量词错位与前提缺失）。
  - `generate_minimal_edit_repair` 与 `build_sft_dataset` 同样按题目契约动态生成修复与扩增样本。
- **`teaching_service.py`**：
  - `build_teaching_item` 动态传递 `domain`、`mandatory_checks` 与 `skill_category`，产出的 `IfThenPatch` 自动填充 `skill_category` 与 `unit_id`，`TeachingItem` 自动携带 `unit_id`、`domain`、`reference_status`。
  - `build_patchbook` 支持按 `skill_category` 与 `unit_id` 聚合与返回分类统计。
- **`byo_chat.py`**：
  - `build_byo_profile_prompt` 与 `build_byo_teaching_prompt` 动态读取轨迹中覆盖的学科与当前题目的 `domain` / `mandatory_checks`，去掉硬编码的 MAT139 字样。
- **`colab_pipeline.py` 与 `colab/train_and_generate.ipynb`**：
  - `format_proof_prompt(latex_statement: str, domain: str | None = None)` 泛化为 `f"### Problem\n{prefix}Prove rigorously: {latex_statement}\n### Thinking\n"`（单参调用完全兼容旧测试）。
  - `export_student_bundle` 在 ZIP 中新增 `problems_snapshot.json`（仅打包本次作用域内学生实际做过的 core 题及其配对 variant 题，不强行混入其他无关单元以免污染；若学生仅做了 1–2 道自定义题，Colab 流程自适应缩放 SFT 扩增规模 `max(8, len(cores) * 4)`，确保极小样本也能稳定跑通）。
  - `load_student_bundle` 与 `run_colab_pipeline_dry_run` 以及 `colab/train_and_generate.ipynb` 优先从 `student_bundle.zip` 内的 `problems_snapshot.json` 加载题库（若旧版 `"1.0"` ZIP 不含快照，自动回退读取本地 `bank_path`），彻底实现**任意自定义新题或跨领域混合题无缝上 Colab 训练**！
- **`llm_client.py`（`OfflineMockLLMClient` 泛用化）**：
  - 保留对 MAT139 级数题（`ser_core_01..12`）的既有精准模拟逻辑以保证 65 项旧测试 100% 稳定通过；
  - 对非级数任意新题，从 `user_prompt` JSON 中提取 `domain`、`title`、`valid_strategies`、`mandatory_checks`、`common_misconceptions`、`skill_category`，动态组装有针对性的模拟追问、微探针、最小修改思维链、Diff/补丁与遮罩校验（例如遮罩校验不再只认级数关键词，还会动态匹配当前题的 `cloze_expected_concept` 与通用证明术语如 `归纳/反证/定义/假设/前提/epsilon/delta/linear/contradiction/induction/bijection`）。

### 5.3 内置 2 号单元：`universal_showcase`（跨领域泛用验证包）

新增 `data/units/universal_showcase/` 作为官方内置跨领域验证与示范单元，涵盖 4 个完全不同的大学数学证明分支（共 8 对 = 16 题，每道题具备平衡的 `$...$` LaTeX、完整 `assumptions / goal / mandatory_checks / prerequisite_cards / reference_proof` 与同构配对变体题）：

1. **极限与微积分证明（2 对 = 4 题）**：
   - $\varepsilon$-$\delta$ 线性/二次函数极限证明（元技能：`quantifier_and_order`）
   - 罗尔定理 / 中值定理证方程根的存在与唯一性（元技能：`existence_and_uniqueness`）
2. **离散数学与通用证明方法（2 对 = 4 题）**：
   - 数学归纳法证不等式/整除命题（元技能：`induction_and_recursion`）
   - 反证法 / 逆否命题证无理性或奇偶性（元技能：`contradiction_and_contrapositive`）
3. **线性代数结构证明（2 对 = 4 题）**：
   - 子空间判定或线性无关性传递证明（元技能：`structure_and_definitions`）
   - 线性变换核（Kernel）/ 特征值正交性证明（元技能：`hypothesis_verification`）
4. **初等数论与实分析基础（2 对 = 4 题）**：
   - 整除与模同余/素数性质证明（元技能：`structure_and_definitions`）
   - 上确界（Supremum）性质或一致连续性证明（元技能：`quantifier_and_order`）

同时配套 `data/units/universal_showcase/primer.json`（通用证明四大基石定义 + 6 张跨学科通用证明技法卡 + 4 道通用证明逻辑热身题），让零基础学生也能直接从任意证明分支起跑。

---

## 6. REST API 与前端交互设计

### 6.1 API 路由（完全向后兼容 + 新增泛用接口）

**既有接口兼容增强**：
- `GET /api/status`：新增返回 `unit_count`、`custom_problem_count`、`default_unit_id`，保留原字段 `api_mode`、`problem_count`、`core_count`、`unit`。
- `GET /api/problems`：支持可选查询参数 `?unit_id=<id>`；不传时默认返回 `mat139_series` 单元题目（保证现有测试与旧客户端行为零变化），传 `?unit_id=all` 返回全库题目。
- `GET /api/primer`、`/api/students/{id}/readiness`、`/api/students/{id}/readiness-check`：支持可选 `?unit_id=<id>`（默认 `"mat139_series"`）。
- `POST /api/students/{id}/dry-run-generate`：支持可选 `?unit_id=<id>`，默认作用域为当前指定单元（不传时沿用 `mat139_series` 兼容旧行为，但优先包含该学生实际提交过草稿的题目）。
- `POST /api/students/{id}/export-bundle`、`POST /api/students/{id}/byo/profile-prompt`、`GET /api/students/{id}/audit`、`GET /api/students/{id}/teaching-items`：均支持可选 `?unit_id=<id>` 过滤；不传时保持全量返回兼容旧接口。其中 `GET /api/students/{id}/audit` 额外返回配对的 `variant_problem`（含其 `reference_proof`、`reference_status` 与 `critic_warnings`），便于 Tab 2 同屏核验 core 与 variant。
- `GET /api/students/{id}/patchbook`：支持可选 `?unit_id=<id>&skill_category=<cat>` 筛选，默认汇总该学生全部单元的跨学科元技能补丁。
- `GET /api/analytics/metrics`、`export.csv`、`export.md`：兼容原有字段，CSV 末尾追加 `unit_id`、`domain`、`skill_category` 列，支持可选 `?unit_id=<id>` 过滤统计。

**新增泛用接口**：
| 方法与路径 | 功能说明 |
| :--- | :--- |
| `GET /api/units` | 列出全部单元包（内置单元 + 已导入单元 + `custom_intake` 自由录题单元）及题量统计 |
| `GET /api/units/{unit_id}/primer` | 获取指定单元的零基础起跑线（自由录题单元返回通用证明指南与单题动态卡片提示） |
| `GET /api/units/{unit_id}/problems` | 获取指定单元的全部题目（含 core 与 variant） |
| `POST /api/units/import` | 上传导入单元包（JSON 或含 `unit.json`/`problems.json`/`primer.json` 的 ZIP，限制 ≤ 20MB，严格校验 `problem_id` 与平衡 `$`） |
| `GET /api/units/{unit_id}/export` | 导出指定单元为可分享的标准 JSON 单元包 |
| `POST /api/problems/ocr-statement` | 上传题目照片/截图 DataURL，OCR 识别为规范 LaTeX 题干（Live 报错返回 502） |
| `POST /api/problems/intake` | 自由录题一键合成（输入题干 + 可选参考解答/学科提示 → 入库 core + variant + 迷你起跑线 + 必检清单） |
| `POST /api/problems/intake/byo-prompt` | 生成零 API BYO-Chat 自由录题提示词 |
| `POST /api/problems/intake/byo-import` | 导入网页 ChatGPT/Gemini 返回的建题 JSON 并入库 core + variant |
| `PATCH /api/problems/{problem_id}/verify-reference` | 主导者在 Tab 2 一键确认 AI 参考证明无误（`ai_verified_by_human`）或在线修改 `reference_proof` 与 `mandatory_checks` |

### 6.2 前端交互升级（`src/mat139_tutor/static/index.html`）

维持现有 5 标签页的清爽学术蓝布局，增量融入多单元与自由录题体验：

1. **顶栏单元切换与一键录题入口**：
   - 顶栏左侧/操作区新增**“证明单元”下拉选择器**（默认选中 `mat139_series` 保持老用户体验，可一键切至“跨领域泛用验证包”或“自由录题库”）；
   - 旁边放置醒目按钮 **`＋ 自由录题 / 拍题`** 与 **`导入单元包`**；
   - **盲法链接（`student_view=1`）严格权限边界（用户已确认）**：复制盲法链接时自动带上 `&unit=<当前单元>`；当 URL 含 `student_view=1` 时，锁定在指定单元（未传 `&unit` 则默认锁定 `mat139_series`），禁用单元下拉切换器并隐藏“＋ 自由录题 / 拍题”与“导入单元包”按钮，防止受控实验被试跳出指定实验单元；而正常打开本地首页（无 `student_view=1`）的个人自学模式则完全开放自由录题、任意切换单元和一键生成。
2. **自由录题弹窗（Modal）**：
   - 支持两种模式切换：**AI 一键解析（支持粘贴/上传题目截图 OCR）** 与 **BYO-Chat 零 API 复制粘贴**；
   - 字段：题干（带实时 KaTeX 预览）、可选学科标签提示、可选粘贴课本/讲义参考解答（附小字提示：无标准答案时系统将双路校验并标为“待抽检”）；
   - 生成成功后自动切换到 `custom_intake` 单元并选中新题，直接展示该题专属迷你起跑线卡片或进入 Tab 1 开写。
3. **Tab 0 与 Tab 1 泛用化**：
   - Tab 0 标题、定义、基准尺、工具卡与热身题全部由当前选中单元动态驱动；若当前单元无热身题（如 `custom_intake`），展示通用的“单题迷你起跑线浏览区”，学生点选任意自录题即可先看该题前置定义/定理小抄。
   - Tab 1 开卷工具箱自动合并展示“**本题目专属前置卡片**（置顶高亮）+ 当前单元通用工具卡”，并在题干下方以可折叠标签展示“已知前提（Assumptions）”与“待证目标（Goal）”。
4. **Tab 2 抽检防伪证增强与 Tab 3 软警告门控（用户已确认）**：
   - 每张抽检卡片展示题目所属 `domain` 徽章、`mandatory_checks` 逐条检查清单，以及配对变体题（`variant_problem`）的参考证明预览；
   - 若 core 或 variant 的 `reference_status == "ai_generated_unverified"`，Tab 2 顶部弹出醒目琥珀色提醒条（并列出 `critic_warnings`），支持展开在线编辑参考证明与 `mandatory_checks` 并一键点击**“确认参考证明严谨”**（转为 `ai_verified_by_human`）；
   - **Tab 3 软警告放行规则**：`ai_generated_unverified` 采用**软警告放行**——个人自学者无需先去 Tab 2 点确认即可直接在 Tab 3 学习与提交变体题，但页面顶部展示醒目的“AI 参考证明未经人工复核，请留意核对每步逻辑”警示条（含 `critic_warnings` 摘要）；仅当 Tab 2 人工标记为 `rejected_fallacy` 时才继续返回 `403` 硬拦截。
5. **Tab 4 跨学科元技能补丁本与分单元报表**：
   - 补丁本顶部增加**按单元筛选**与**按证明元技能筛选**胶囊按钮，每张补丁卡显示元技能标签；
   - A/B 报表支持切换“全部单元汇总 / 当前单元统计”。

---

## 7. 关键设计决策与留给实现者的空间

### 已明确的工程决策与多单元语义（Design Calls）
1. **包名与兼容策略**：保留 `mat139_tutor` 包名与 `ProofProblem` 类名，不进行破坏性重命名，确保现有 65 项测试与旧学生目录零迁移成本运行。
2. **多单元教学包合并与审校重置语义（关键决策）**：`StudentStorage.import_teaching_bundle` 升级为**按 `item_id` 合并覆盖（而非全量擦除其他单元教学项）**，且**仅重置本次导入所覆盖的 `item_id` 的审核状态为 `pending`**。这样：
   - 学生先后在不同单元生成/导入教学包时，旧单元的教学项与补丁完整保留，确保 Tab 4 跨单元元技能补丁本有效；
   - 同一单元重新导入/重跑 `dry-run-generate` 时，被覆盖的 `item_id` 审核状态自动重置为 `pending`，100% 兼容原有防陈旧 `approved` 回归测试。
   - 若需要全量替换模式，方法保留可选参数 `replace_all: bool = False`。
3. **在线修订实时生效（无需级联扫描学生文件）**：当主导者在 Tab 2 通过 `PATCH /api/problems/{problem_id}/verify-reference` 修订了题目的 `reference_proof`、`mandatory_checks` 或将 `reference_status` 置为 `ai_verified_by_human` 时，仅原子更新 `UnitRegistry` 中的题目源；`list_audit_items`、`get_teaching_view` 与 `submit_variant_proof` 在运行时实时回查 `UnitRegistry` 获取最新 `reference_status`、`critic_warnings`、`mandatory_checks` 与 `reference_proof`（若题目已被人工修订过参考证明，则 Tab 3 对照组展示的 `formal_proof` 优先使用最新人工修订版），零脏数据且免去扫描全部学生目录。
4. **学生画像与多单元作用域**：`student_profile.json` 保持为学生级统一认知画像（体现跨数学分支的思考习惯）；`export-bundle`、`dry-run-generate`、`byo/profile-prompt`、`audit`、`teaching-items`、`analytics` 均支持可选 `?unit_id=<id>` 过滤，既能做单单元严格无污染的受控实验，也能做跨单元混合蒸馏。
5. **自由录题作用域**：自由录题统一归入全局 `custom_intake` 单元（`data/custom_problems/custom_bank.json`），记录 `created_by_student_id` 元信息但不创建学生目录，防止污染 A/B 报表学生总数。
6. **Colab 跨题型训练机制**：通过在 `student_bundle.zip` 中附带 `problems_snapshot.json`（仅含本次作用域内学生做过的 core + variant 题）解决自定义新题与多单元题上云训练的问题，Colab Notebook 优先读取快照、缺失时回退本地题库，并在仅 1–2 道题时自适应缩放 SFT 样本量。
7. **分单元热身记录存储**：`mat139_series` 继续沿用 `readiness.json`，其余单元使用 `readiness_<unit_id>.json`。

### 留给实现者（Builder）自主细化的事项
- `universal_showcase` 单元内 16 道跨分支数学证明题的具体题干选材与完整证明文本（需满足 LaTeX `$` 与 `{}` 平衡性测试、4 个分支各 2 对 core/variant 严格配对）。
- 自由录题弹窗的具体 CSS 样式细节、响应式窄屏折叠排版及 Toast 文案。
- `UnitRegistry` 内部缓存刷新机制与文件写入原子替换（沿用现有 `.tmp -> replace` 模式）。
- 新增自动化回归测试的用例拆分与文件组织（需完整覆盖：旧 65 项全绿、多单元切换与导入校验、自由录题 OCR/合成/BYO-Chat/双路挑刺状态标记、`ai_generated_unverified` 复核更新、跨单元 `problems_snapshot.json` Colab dry-run、元技能补丁本筛选、反幽灵学生与盲法隔离不退化）。
