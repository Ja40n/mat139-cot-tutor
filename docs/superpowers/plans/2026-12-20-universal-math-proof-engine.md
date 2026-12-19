# 通用数学证明思维蒸馏引擎（Universal Math Proof Engine）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `mat139-cot-tutor`（`v0.1.3`）升级为泛用优先、领域无关的通用数学证明思维蒸馏引擎，支持可插拔多单元包、一等公民级任意数学证明题自由录题/拍题合成、跨分支元技能补丁本以及跨领域 Colab 训练，同时保持 100% 向后兼容。

**Architecture:** 在保留 `mat139_tutor` 包名与 `ProofProblem` 类名的前提下，用“通用证明契约（Proof Contract）”扩展数据模型，由新模块 `unit_registry.py` 统一管理内置/导入/自定义单元包，由 `problem_intake.py` 完成任意新题 OCR、双路 Adversarial Critic 参考证明校验、迷你起跑线与同构变体题合成；所有推理/裁判/教学/BYO-Chat/Colab 流水线全部动态读取题目契约并通过 `student_bundle.zip` 内的 `problems_snapshot.json` 打通跨领域上云训练。

**Tech Stack:** Python 3.10+（项目 `.venv` 为 3.14.7）、FastAPI、Pydantic v2、OpenAI-compatible LLM/Vision Client、Vanilla JS + KaTeX、Pytest、Colab QLoRA/DPO (`trl`/`peft`/`bitsandbytes`)。

**Spec:** [2026-12-20-universal-math-proof-engine-design.md](file:///C:/Users/Adaptation/.gemini/antigravity/scratch/mat139-cot-tutor/docs/superpowers/specs/2026-12-20-universal-math-proof-engine-design.md)

## Global Constraints

- 保留包名 `mat139_tutor` 与类名 `ProofProblem`，所有既有 65 项 `pytest` 测试与旧 `data/mat139_series_bank.json` / `data/students/` 零破坏持续通过。
- 只读 GET 接口绝不创建学生目录（防幽灵学生）；自由录题持久化至 `data/custom_problems/custom_bank.json`，不创建学生目录。
- `ai_generated_unverified` 在 Tab 3 采用**软警告放行**（顶部警示条 + `critic_warnings` 摘要）；仅 Tab 2 标记 `rejected_fallacy` 时在 Tab 3 返回 `403` 硬拦截。
- `student_view=1` 盲法链接严格锁定在 `&unit=<unit_id>`（默认 `mat139_series`），禁用单元切换器并隐藏“＋自由录题/拍题”与“导入单元包”按钮；普通打开首页全功能开放。
- 所有新增/导入题目及参考证明必须保证 LaTeX `$` 奇偶平衡与 `{}` 平衡；ZIP 上传上限 20 MB，单成员解压上限 10 MB；上游 LLM 失败统一返回 HTTP `502`（绝不 `500`）。
- 零新增重型第三方 Python 依赖（仅使用现有 `pyproject.toml` 依赖与标准库）。

## Review Focus

1. **多单元交替导入/生成教学包不得擦除其他单元数据**：先后在 `mat139_series` 与 `universal_showcase` 生成教学包时，旧单元项与审核决定必须完整保留；同一单元重导覆盖同 `item_id` 时仅将覆盖项的审核状态重置为 `pending`（测试绑定于 Task 1）。
2. **自由录题异常输入与 Critic 残留疑点安全处理**：空文本或非数学证明输入返回 `422`；AI 返回不平衡 `$` 自动安全清理不引发 KaTeX 崩溃；Critic 重写后仍有疑点时仍落盘 `ai_generated_unverified` 并完整保留 `critic_warnings`（测试绑定于 Task 3）。
3. **恶意/冲突单元包导入防御**：包含路径穿越 `unit_id`、非法/重复 `problem_id`、试图覆盖内置 `ser_core_01`、或超出 20 MB / 10 MB 限制的导入请求必须原样拒绝（`400/413`）且不写脏盘（测试绑定于 Task 1 与 Task 6）。
4. **Tab 2 在线修订参考证明后 Tab 3 实时生效**：`PATCH /api/problems/{problem_id}/verify-reference` 修改 `reference_proof` 并设为 `ai_verified_by_human` 后，已落盘 `TeachingItem` 在 Tab 3 对照组立即展示最新 `formal_proof` 且消除未复核软警告，同时 `rejected_fallacy` 仍返回 `403`（测试绑定于 Task 6）。
5. **单题自定义快照上 Colab 与旧版 `"1.0"` Bundle 回退兼容**：仅含 1 道自录数论题的 `student_bundle.zip` 附带 `problems_snapshot.json` 可独立跑通 dry-run；不含快照的旧版 `"1.0"` ZIP 自动回退 `bank_path` 不崩溃（测试绑定于 Task 5）。

---

### 文件结构总览

- **新建**：
  - `src/mat139_tutor/unit_registry.py` — 多单元包加载、导入/导出、自由录题落盘与在线修订（`UnitRegistry`）
  - `src/mat139_tutor/problem_intake.py` — 通用题干 OCR、AI 双路 Critic 合成 core+variant、BYO-Chat 建题
  - `data/units/universal_showcase/{unit.json,primer.json,problems.json}` — 跨领域泛用验证单元（4 分支 16 题 + 通用起跑线）
  - `tests/test_universal_schemas_and_registry.py`、`tests/test_problem_intake.py`、`tests/test_domain_agnostic_engine.py`、`tests/test_universal_api_and_ui.py`
- **修改**：
  - `src/mat139_tutor/schemas.py`、`storage.py`、`llm_client.py`、`capture_service.py`、`judge_and_augment.py`、`teaching_service.py`、`byo_chat.py`、`analytics.py`、`colab_pipeline.py`、`app.py`
  - `colab/train_and_generate.ipynb`、`scripts/verify_colab_notebook.py`、`src/mat139_tutor/static/index.html`

---

### Task 1: 通用证明契约模型、多单元存储合并与 `UnitRegistry`

**Files:**
- Modify: `src/mat139_tutor/schemas.py`
- Modify: `src/mat139_tutor/storage.py`
- Create: `src/mat139_tutor/unit_registry.py`
- Test: `tests/test_universal_schemas_and_registry.py`

**Interfaces:**
- Consumes: 现有 `StudentStorage`、`data/mat139_series_bank.json`、`data/mat139_primer.json`
- Produces:
  - `schemas.py`: `META_SKILL_CATEGORIES: dict[str, str]`, `PrerequisiteCard`, `UnitPackMeta`, `UnitPack`, 扩展后的 `ProofProblem` / `IfThenPatch` / `TeachingItem` / `ReadinessAttempt` / `StudentBundleManifest`
  - `storage.py`:
    - `import_teaching_bundle(student_id: str, bundle_zip: Path, *, replace_all: bool = False) -> list[TeachingItem]`
    - `save_readiness_attempt(student_id: str, attempt: ReadinessAttempt, *, unit_id: str | None = None) -> Path`
    - `load_readiness_attempt(student_id: str, *, unit_id: str = "mat139_series") -> ReadinessAttempt | None`
    - `export_student_bundle(student_id: str, out_zip: Path, *, problems_snapshot: list[ProofProblem] | None = None, unit_id: str | None = None) -> Path`
  - `unit_registry.py`:
    - `UnitValidationError(ValueError)`
    - `class UnitRegistry`:
      - `__init__(self, data_dir: Path, *, default_bank_path: Path | None = None, default_primer_path: Path | None = None, builtin_units_dir: Path | None = None)`
      - `list_units() -> list[dict]`
      - `get_unit_meta(unit_id: str) -> UnitPackMeta | None`
      - `get_primer(unit_id: str) -> dict`
      - `list_problems(unit_id: str | None = None) -> list[ProofProblem]`
      - `get_problem(problem_id: str) -> ProofProblem | None`
      - `get_variant_for_core(core_problem_id: str) -> ProofProblem | None`
      - `add_custom_problem_pair(core: ProofProblem, variant: ProofProblem) -> tuple[ProofProblem, ProofProblem]`
      - `verify_or_update_reference(problem_id: str, *, reference_proof: str | None = None, mandatory_checks: list[str] | None = None, reference_status: str = "ai_verified_by_human") -> ProofProblem`
      - `import_unit_pack_json(raw_payload: dict) -> UnitPackMeta`
      - `import_unit_pack_zip(zip_path: Path) -> UnitPackMeta`
      - `export_unit_pack_json(unit_id: str) -> dict`

- [ ] **Step 1: 编写失败测试 `tests/test_universal_schemas_and_registry.py`**

覆盖：
1. `test_proof_problem_backward_compat_and_universal_fields`: 验证旧 `mat139_series_bank.json` 原样通过校验，且任意数论/线代 `ProofProblem(answer_type="proof", domain="Number Theory", mandatory_checks=[...], prerequisite_cards=[...])` 校验通过。
2. `test_import_teaching_bundle_merges_across_units_and_resets_only_overwritten_audit`（Review Focus #1）: 学生先导入 `item_ser_core_01` 并审为 `approved`，再导入 `item_uni_core_01` 时 `item_ser_core_01` 与其 `approved` 状态保持完整；随后重新导入 `item_ser_core_01` 时仅 `item_ser_core_01` 重置为 `pending`。
3. `test_readiness_storage_isolates_units_while_preserving_mat139_filename`: `mat139_series` 写入 `readiness.json`，其他单元写入 `readiness_<unit_id>.json`，互不覆盖。
4. `test_unit_registry_custom_pair_verify_and_security_validation`（Review Focus #3）: 验证 `add_custom_problem_pair` 持久化且不创建 `students/` 目录；`verify_or_update_reference` 更新 `reference_proof` 与状态；`import_unit_pack_json` 拒绝路径穿越 `unit_id`、重复 `problem_id` 及试图覆盖 `ser_core_01` 的冲突包（抛出 `UnitValidationError` 且不落盘）。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_schemas_and_registry.py -v`  
Expected: FAIL（`UnitRegistry` / 新字段不存在）。

- [ ] **Step 3: 扩展 `src/mat139_tutor/schemas.py`**

新增 `META_SKILL_CATEGORIES`（8 类标准元技能中英文映射）、`PrerequisiteCard`、`UnitPackMeta`、`UnitPack`；放宽 `ProofProblem.answer_type: str = "proof"` 并添加设计文档 §4.1 全部带默认值的泛用字段（含 `critic_warnings: list[str] = Field(default_factory=list)`）；扩展 `IfThenPatch`、`TeachingItem`、`ReadinessAttempt`、`StudentBundleManifest`。

- [ ] **Step 4: 升级 `src/mat139_tutor/storage.py`**

按接口实现：
1. `import_teaching_bundle(..., replace_all: bool = False)`：默认按 `item_id` 合并现有 `teaching_items.json`（覆盖同 `item_id`、保留其他单元项），仅删除被覆盖 `item_id` 对应的 `audit_decisions.json` 条目；`replace_all=True` 时沿用全量清空逻辑。
2. `save_readiness_attempt` / `load_readiness_attempt` 按 `unit_id` 路由文件名（`"mat139_series"` → `readiness.json`，其余校验 `_STUDENT_ID_RE` 后用 `readiness_<unit_id>.json`）。
3. `export_student_bundle(..., problems_snapshot=None, unit_id=None)`：传 `unit_id` 时仅导出属于该单元（依据 `problems_snapshot` 或调用方过滤后的 `traces`）的轨迹与对应单元 `readiness`；若提供了 `problems_snapshot`，写入 `problems_snapshot.json` 并在 `manifest.included_problem_ids` 记录 ID 列表。

- [ ] **Step 5: 实现 `src/mat139_tutor/unit_registry.py`**

实现 `UnitRegistry`：
- 自动挂载 `mat139_series`（读取 `default_bank_path` / `default_primer_path`）、扫描 `builtin_units_dir`（默认 `DEFAULT_DATA_DIR / "units"`）与 `data_dir / "units"` 中的单元包、以及虚拟/持久化单元 `custom_intake`（`data_dir / "custom_problems" / "custom_bank.json"`）。
- `import_unit_pack_json` / `import_unit_pack_zip` 严格校验 `unit_id` 与所有 `problem_id` 匹配 `^[A-Za-z0-9_-]{1,64}$`、禁止覆盖内置 `mat139_series` 或已有其他单元 `problem_id`、校验每个 ZIP 成员 ≤ 10 MB 且 `$` 奇偶平衡，原子写入 `.tmp -> replace`。
- `verify_or_update_reference` 支持更新自定义题或导入单元题的 `reference_proof`、`mandatory_checks`、`reference_status` 并清空已人工确认后的 `critic_warnings`。

- [ ] **Step 6: 运行测试验证全部通过（含原有 65 项）**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_schemas_and_registry.py tests/test_storage.py tests/test_qa_regressions.py -v`  
Expected: 全部 PASS。

- [ ] **Step 7: Commit**

```bash
git add src/mat139_tutor/schemas.py src/mat139_tutor/storage.py src/mat139_tutor/unit_registry.py tests/test_universal_schemas_and_registry.py
git commit -m "feat: add universal proof contract schemas, multi-unit storage merge, and UnitRegistry"
```

---

### Task 2: 内置跨领域泛用验证单元包 `universal_showcase`

**Files:**
- Create: `data/units/universal_showcase/unit.json`
- Create: `data/units/universal_showcase/primer.json`
- Create: `data/units/universal_showcase/problems.json`
- Modify: `tests/test_universal_schemas_and_registry.py`（追加内容完整性与数学 LaTeX 平衡测试）

**Interfaces:**
- Consumes: Task 1 的 `UnitRegistry`、`ProofProblem`、`UnitPackMeta`、`META_SKILL_CATEGORIES`
- Produces: 可直接被 `UnitRegistry` 加载的官方 2 号内置单元 `universal_showcase`（4 个数学分支 × 2 对 = 16 题 + 通用证明起跑线）

- [ ] **Step 1: 追加失败测试 `test_universal_showcase_unit_pack_integrity_and_balanced_latex`**

在 `tests/test_universal_schemas_and_registry.py` 中断言：
- `UnitRegistry` 能发现 `mat139_series`、`universal_showcase`、`custom_intake` 三个单元；
- `universal_showcase` 包含 8 道 `core` 题与 8 道成对 `variant` 题，覆盖至少 4 个不同数学 `domain`（微积分极限/中值定理、离散归纳/反证、线性代数、数论/实分析）；
- 每道题非空 `assumptions`、`goal`、`mandatory_checks`（≥ 2 条）、`prerequisite_cards`（≥ 1 张）、有效 `skill_category`；
- 所有 `latex_statement`、`reference_proof` 及 `primer.json` 公式 `$` 数量为偶数且每个 `$...$` 内 `{}` 平衡；
- `primer.json` 包含 `definitions`（≥ 3）、`tool_cards`（≥ 6）与 `readiness_quiz`（4 题，含合法 `correct_index`）。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_schemas_and_registry.py::test_universal_showcase_unit_pack_integrity_and_balanced_latex -v`  
Expected: FAIL（目录/文件不存在）。

- [ ] **Step 3: 编写 `data/units/universal_showcase/{unit.json,primer.json,problems.json}`**

按设计文档 §5.3 精选 8 对高质量大学数学证明题（全部使用清晰严谨的证明文本与规范 `$...$` 定界符）：
1. $\varepsilon$-$\delta$ 极限证明（一次/二次函数，配对变体）
2. 罗尔定理 / 中值定理证唯一实根（配对变体）
3. 数学归纳法证不等式/整除命题（配对变体）
4. 反证法 / 逆否命题证 $\sqrt{2}$ 类无理性与奇偶命题（配对变体）
5. 线性代数子空间 / 线性无关性传递证明（配对变体）
6. 线性变换核（Kernel）或对称矩阵特征向量正交性证明（配对变体）
7. 初等数论整除与模同余性质证明（配对变体）
8. 实分析上确界（Supremum）刻画 / 一致连续性证明（配对变体）

- [ ] **Step 4: 运行测试验证通过**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_schemas_and_registry.py -v`  
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add data/units/universal_showcase/ tests/test_universal_schemas_and_registry.py
git commit -m "feat: add universal_showcase cross-domain math proof unit pack (16 problems)"
```

---

### Task 3: 自由录题 / 拍题双路合成流水线与泛用离线模拟器

**Files:**
- Create: `src/mat139_tutor/problem_intake.py`
- Modify: `src/mat139_tutor/llm_client.py`
- Test: `tests/test_problem_intake.py`

**Interfaces:**
- Consumes: Task 1 的 `ProofProblem`、`PrerequisiteCard`、`META_SKILL_CATEGORIES`、`parse_json_payload`、`parse_bool_strict`
- Produces:
  - `problem_intake.py`:
    - `InvalidProblemInputError(ValueError)`
    - `sanitize_balanced_latex(text: str) -> str`
    - `ocr_problem_statement(image_data_url: str, llm: LLMClient) -> dict`（返回 `{"latex_statement": str, "extracted_reference_proof": str, "domain_hint": str}`）
    - `synthesize_custom_problem(latex_statement: str, llm: LLMClient, *, reference_proof: str | None = None, domain_hint: str = "", title_hint: str = "", unit_id: str = "custom_intake", created_by_student_id: str | None = None) -> tuple[ProofProblem, ProofProblem]`
    - `build_byo_intake_prompt(latex_statement: str, *, reference_proof: str | None = None, domain_hint: str = "") -> str`
    - `import_byo_intake_json(raw_json: str, latex_statement: str, *, reference_proof: str | None = None, unit_id: str = "custom_intake", created_by_student_id: str | None = None) -> tuple[ProofProblem, ProofProblem]`
  - `llm_client.py`: `OfflineMockLLMClient` 保持 MAT139 级数题原行为不变，新增对任意非级数题（含 intake 合成、adversarial critic、题干 OCR、动态按题目 JSON 生成追问/微探针/修复/Diff/补丁/遮罩校验）的泛用支持。

- [ ] **Step 1: 编写失败测试 `tests/test_problem_intake.py`**

覆盖：
1. `test_synthesize_custom_problem_offline_produces_paired_core_variant_and_prereq_cards`: 传入一道全新抽象代数/数论证明题（如“Prove that every subgroup of a cyclic group is cyclic”），无参考解答时返回成对 `core` + `variant`，`core.reference_status == "ai_generated_unverified"`、`variant.paired_core_id == core.problem_id`、`len(core.prerequisite_cards) >= 2`、`len(core.mandatory_checks) >= 2`。
2. `test_synthesize_custom_problem_with_user_reference_marks_user_provided`: 传入 `reference_proof` 时 `reference_status == "user_provided"` 且不触发 AI 生成覆盖用户证明。
3. `test_adversarial_critic_triggers_rewrite_and_persists_residual_warnings`（Review Focus #2）: 注入伪造 LLM（首轮 Critic 指出缺陷 → 触发定向重写 → 二轮仍残余 1 条警告），验证仍落盘 `ai_generated_unverified` 且 `critic_warnings` 包含残留警告；同时验证 AI 返回奇数个 `$` 时被 `sanitize_balanced_latex` 修复为偶数个 `$`。
4. `test_intake_rejects_empty_or_non_proof_input`（Review Focus #2）: 空字符串、纯空格或过短无意义输入抛出 `InvalidProblemInputError`。
5. `test_byo_intake_prompt_and_import_roundtrip`: 验证 `build_byo_intake_prompt` 生成结构化提示词，`import_byo_intake_json` 能解析带 LaTeX 反斜杠的 JSON 并装配成对 `core` + `variant`。
6. `test_ocr_problem_statement_extracts_statement_and_optional_solution`: 验证通用题干 OCR 返回字段契约。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_problem_intake.py -v`  
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 升级 `src/mat139_tutor/llm_client.py` 中的 `OfflineMockLLMClient`**

- 在 `complete_json` 与 `complete_vision_json` 中增加识别：`"problem statement ocr"`、`"problem intake"`、`"adversarial critic"`、`"rewrite proof"`；
- 为现有 `"cued recall"`、`"micro-probe"`、`"minimal-edit repair"`、`"thinking diff"`、`"cloze"` 在遇到非 MAT139 级数题（判断 `user_prompt` JSON 中存在 `domain` 且不含级数特征）时，动态提取 `title`、`domain`、`valid_strategies`、`mandatory_checks`、`common_misconceptions`、`skill_category`、`cloze_expected_concept` 返回贴合该题的确定性 JSON（绝不破坏原有 MAT139 级数 12 题的模拟结果）。

- [ ] **Step 4: 实现 `src/mat139_tutor/problem_intake.py`**

严格按设计文档 §5.1 实现：
- 输入校验（长度 < 6 或无字母/数学符号抛 `InvalidProblemInputError`）；
- `sanitize_balanced_latex`：若字符串中 `$` 个数为奇数，自动补齐或转义尾端悬空 `$`；
- 无参考答案时执行 Step 2a（生成分步参考证明）→ Step 2b（Adversarial Critic 审校）→ 若 `has_issues=True` 触发一次定向重写并再复核，残留疑点存入 `critic_warnings`，强制标 `reference_status="ai_generated_unverified"`；
- 自动生成 `custom_<8hex>_core` 与 `custom_<8hex>_var` 成对 ID。

- [ ] **Step 5: 运行测试验证通过（含旧回归测试）**

Run: `.\.venv\Scripts\pytest.exe tests/test_problem_intake.py tests/test_qa_regressions.py -v`  
Expected: 全部 PASS。

- [ ] **Step 6: Commit**

```bash
git add src/mat139_tutor/problem_intake.py src/mat139_tutor/llm_client.py tests/test_problem_intake.py
git commit -m "feat: add universal problem intake pipeline with adversarial critic and domain-agnostic mock client"
```

---

### Task 4: 核心服务全面去硬编码与跨分支元技能补丁/统计

**Files:**
- Modify: `src/mat139_tutor/capture_service.py`
- Modify: `src/mat139_tutor/judge_and_augment.py`
- Modify: `src/mat139_tutor/teaching_service.py`
- Modify: `src/mat139_tutor/byo_chat.py`
- Modify: `src/mat139_tutor/analytics.py`
- Test: `tests/test_domain_agnostic_engine.py`

**Interfaces:**
- Consumes: Task 1 的通用 `ProofProblem`、`META_SKILL_CATEGORIES`、`IfThenPatch`、`TeachingItem`
- Produces:
  - `capture_service.py`、`judge_and_augment.py`、`teaching_service.py`、`byo_chat.py`：全部提示词改为动态注入 `problem.domain / assumptions / goal / proof_methods / mandatory_checks / common_misconceptions`，去除对 `"UTM MAT139H5"` / `"infinite series"` 的硬编码。
  - `teaching_service.py`: `build_patchbook(items: list[TeachingItem], *, unit_id: str | None = None, skill_category: str | None = None) -> list[dict]`（每条包含 `skill_category`、`skill_label`、`unit_ids`）
  - `analytics.py`:
    - `compute_experiment_metrics(storage: StudentStorage, student_ids: list[str] | None = None, *, unit_id: str | None = None, problem_unit_map: dict[str, str] | None = None) -> dict`
    - `export_experiment_csv(storage: StudentStorage, *, unit_id: str | None = None, problem_meta_map: dict[str, ProofProblem] | None = None) -> str`（在末尾追加 `unit_id,domain,skill_category` 三列，兼容旧前 15 列顺序）
    - `export_experiment_markdown(storage: StudentStorage, *, unit_id: str | None = None, problem_unit_map: dict[str, str] | None = None) -> str`

- [ ] **Step 1: 编写失败测试 `tests/test_domain_agnostic_engine.py`**

覆盖：
1. `test_prompts_inject_problem_domain_and_mandatory_checks_without_mat139_hardcoding`: 用录制型 `SpyLLM` 运行 `transcribe_scratchpad_image`、`generate_cued_recall_questions`、`generate_micro_probes`、`evaluate_proof_two_stage`、`generate_minimal_edit_repair`、`build_teaching_item`、`build_byo_teaching_prompt`，传入一道线性代数证明题，断言所有发给 LLM 的提示词中均包含该题 `domain` 与 `mandatory_checks` 且**不包含** `"MAT139"` 或 `"infinite series"`。
2. `test_build_patchbook_filters_by_unit_and_meta_skill_category`: 构造横跨 `mat139_series` 和 `universal_showcase` 的教学项，验证默认返回跨单元聚合补丁（带 `skill_category` 与 `skill_label`），且 `?unit_id=` 与 `?skill_category=` 过滤精准生效。
3. `test_analytics_filters_by_unit_and_appends_universal_csv_columns`: 验证 `compute_experiment_metrics(..., unit_id="universal_showcase")` 仅统计目标单元，且 `export_experiment_csv` 首行保留原有前 15 列并在末尾追加 `unit_id,domain,skill_category`。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_domain_agnostic_engine.py -v`  
Expected: FAIL（提示词仍含硬编码 MAT139，参数签名尚未支持过滤）。

- [ ] **Step 3: 改造 `capture_service.py`、`judge_and_augment.py`、`teaching_service.py`、`byo_chat.py`**

逐文件清理硬编码，将 `problem.domain`、`problem.assumptions`、`problem.goal`、`problem.proof_methods or problem.valid_strategies`、`problem.mandatory_checks` 动态注入 prompt payload 与 system prompt；在 `build_teaching_item` 和 `import_byo_teaching_json` 中自动填充 `TeachingItem.unit_id`、`domain`、`reference_status` 与 `IfThenPatch.skill_category`、`unit_id`；升级 `build_patchbook` 支持按 `unit_id` 与 `skill_category` 过滤并返回中文元技能标签。

- [ ] **Step 4: 升级 `src/mat139_tutor/analytics.py`**

为 `compute_experiment_metrics`、`export_experiment_csv`、`export_experiment_markdown` 增加可选 `unit_id` 过滤与元信息映射；CSV 末尾追加 `unit_id,domain,skill_category`（并经 `_sanitize_csv_cell` 清洗）。

- [ ] **Step 5: 运行测试验证全部通过**

Run: `.\.venv\Scripts\pytest.exe tests/test_domain_agnostic_engine.py tests/test_capture_service.py tests/test_judge_and_augment.py tests/test_teaching_service.py tests/test_byo_chat_and_patchbook.py tests/test_analytics_and_transfer.py -v`  
Expected: 全部 PASS。

- [ ] **Step 6: Commit**

```bash
git add src/mat139_tutor/capture_service.py src/mat139_tutor/judge_and_augment.py src/mat139_tutor/teaching_service.py src/mat139_tutor/byo_chat.py src/mat139_tutor/analytics.py tests/test_domain_agnostic_engine.py
git commit -m "feat: make capture, judge, teaching, BYO-Chat, and analytics domain-agnostic"
```

---

### Task 5: Colab 跨领域快照流水线与 Notebook 升级

**Files:**
- Modify: `src/mat139_tutor/colab_pipeline.py`
- Modify: `colab/train_and_generate.ipynb`
- Modify: `scripts/verify_colab_notebook.py`
- Modify: `tests/test_colab_pipeline.py`

**Interfaces:**
- Consumes: Task 1 的 `StudentStorage.export_student_bundle(..., problems_snapshot=...)`、Task 4 的领域无关 `judge_and_augment` 与 `teaching_service`
- Produces:
  - `colab_pipeline.py`:
    - `format_proof_prompt(latex_statement: str, domain: str | None = None) -> str`
    - `load_student_bundle(student_bundle_zip: Path)`（保持原 3 元组返回签名向后兼容）
    - `load_problems_snapshot_from_bundle(student_bundle_zip: Path) -> list[ProofProblem] | None`
    - `run_colab_pipeline_dry_run(..., bank_path: Path | None = None, ...)`：优先从 `student_bundle_zip` 内的 `problems_snapshot.json` 加载题库，缺失时回退 `bank_path`；支持仅 1–2 道自定义题的极小样本自适应 SFT 规模。

- [ ] **Step 1: 追加失败测试到 `tests/test_colab_pipeline.py`**

覆盖（Review Focus #5）：
1. `test_dry_run_uses_problems_snapshot_for_single_custom_number_theory_problem`: 学生仅录 1 道自定义数论题（不在 `mat139_series_bank.json` 中），导出带 `problems_snapshot.json` 的 `student_bundle.zip`，以 `bank_path=None`（或指向 MAT139 题库）运行 `run_colab_pipeline_dry_run`，断言成功产出该数论题的 `TeachingItem` 且 `domain == "Number Theory"`。
2. `test_format_proof_prompt_is_domain_agnostic`: 断言 `format_proof_prompt(stmt, domain="Linear Algebra")` 包含 `"### Problem"`、`"### Thinking"`、`"Linear Algebra"` 且不含 `"convergence or divergence"`。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_colab_pipeline.py -v`  
Expected: 新增 2 项 FAIL。

- [ ] **Step 3: 升级 `src/mat139_tutor/colab_pipeline.py` 与 `colab/train_and_generate.ipynb`**

- 泛化 `format_proof_prompt` 与 `_default_teaching_item`；
- 新增 `load_problems_snapshot_from_bundle(student_bundle_zip)` 并在 `run_colab_pipeline_dry_run` 中优先使用快照（回退 `bank_path`）；
- 同步更新 `colab/train_and_generate.ipynb`：优先通过 `load_problems_snapshot_from_bundle` 加载题库，回退读取 `data/mat139_series_bank.json`，更新提示文案与 `format_proof_prompt(p.latex_statement, p.domain)` 调用，保留所有既有保护（`prepare_model_for_kbit_training`、`use_cache=False`、`processing_class=tokenizer`、`ref_adapter_name`、`.unload()`、`if not all_pairs:`）。
- 确认 `scripts/verify_colab_notebook.py` 通过（若需补校验 `load_problems_snapshot_from_bundle` 同步更新）。

- [ ] **Step 4: 运行测试与 Colab AST 预检**

Run: `.\.venv\Scripts\pytest.exe tests/test_colab_pipeline.py tests/test_colab_and_bank_integrity.py -v` 和 `.\.venv\Scripts\python.exe scripts/verify_colab_notebook.py`  
Expected: 全部 PASS 且输出 `OK`。

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/colab_pipeline.py colab/train_and_generate.ipynb scripts/verify_colab_notebook.py tests/test_colab_pipeline.py
git commit -m "feat: generalize Colab pipeline and notebook via bundle problems_snapshot.json"
```

---

### Task 6: 后端通用 REST API 集成与实时回查防伪证门控

**Files:**
- Modify: `src/mat139_tutor/app.py`
- Test: `tests/test_universal_api_and_ui.py`

**Interfaces:**
- Consumes: Task 1 `UnitRegistry`、Task 3 `problem_intake`、Task 4 领域无关服务、Task 5 `colab_pipeline`
- Produces:
  - 既有全部接口 100% 兼容并支持可选 `?unit_id=`（默认 `mat139_series` 兼容旧测试）
  - 新增设计文档 §6.1 全部 10 个路由：`/api/units`、`/api/units/{unit_id}/primer`、`/api/units/{unit_id}/problems`、`/api/units/import`、`/api/units/{unit_id}/export`、`/api/problems/ocr-statement`、`/api/problems/intake`、`/api/problems/intake/byo-prompt`、`/api/problems/intake/byo-import`、`PATCH /api/problems/{problem_id}/verify-reference`
  - 实时回查语义：`list_audit_items`、`get_teaching_view`、`submit_variant_proof` 每次实时查 `registry.get_problem(...)` 获取最新 `reference_status`、`critic_warnings`、`mandatory_checks` 与 `reference_proof`。

- [ ] **Step 1: 编写失败测试 `tests/test_universal_api_and_ui.py`（后端 API 部分）**

覆盖：
1. `test_units_listing_switching_and_import_export_security`（Review Focus #3）: 验证 `GET /api/units` 返回 3 个单元；`POST /api/units/import` 导入新单元成功并可导出；恶意路径穿越 `unit_id` / 冲突 `problem_id` / 超大 ZIP 返回 `400` / `413`。
2. `test_custom_problem_intake_full_closed_loop_with_soft_warning_and_live_verify`（Review Focus #4）:
   - `POST /api/problems/intake` 录入全新数论题（无参考答案）→ 不产生幽灵学生（`total_students == 0`）；
   - 提交草稿 → `POST /api/students/u1/dry-run-generate?unit_id=custom_intake` 生成教学项；
   - `GET /api/students/u1/audit` 同屏返回 `problem` 与 `variant_problem` 及 `reference_status == "ai_generated_unverified"`；
   - `GET /api/students/u1/teaching/{item_id}?mode=treatment` 软警告放行（HTTP `200`，含 `reference_status == "ai_generated_unverified"` 与 `critic_warnings`）；
   - 主导者调用 `PATCH /api/problems/{core_id}/verify-reference` 修订 `reference_proof = "Human verified proof."` → 立即复查 Tab 3 对照组视图，`formal_proof == "Human verified proof."` 且 `reference_status == "ai_verified_by_human"`；
   - 主导者再将某题标为 `rejected_fallacy` → Tab 3 仍严格返回 `403`。
3. `test_custom_intake_ocr_and_byo_endpoints_and_502_error_handling`: 验证 `/api/problems/ocr-statement`、`/api/problems/intake/byo-prompt`、`/api/problems/intake/byo-import` 正常闭环，且注入 `FailingLLM` 时 `ocr-statement` 与 `intake` 返回 `502` 而非 `500`。
4. `test_export_bundle_includes_problems_snapshot_for_custom_and_filtered_unit`: 验证 `POST /api/students/u1/export-bundle?unit_id=custom_intake` 导出的 ZIP 内含 `problems_snapshot.json` 且包含自定义 core + variant 题。

- [ ] **Step 2: 运行测试确认失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_api_and_ui.py -v`  
Expected: FAIL（新路由不存在，404）。

- [ ] **Step 3: 改造 `src/mat139_tutor/app.py`**

将静态 `bank_by_id` 替换为 `UnitRegistry(resolved_data_dir, default_bank_path=resolved_bank_path, default_primer_path=resolved_primer_path)`；接入全部 10 个新路由；在 `export_bundle` 和 `dry_run_generate` 中构造并传入 `problems_snapshot`；在 `list_audit_items`、`get_teaching_view`、`submit_variant_proof` 中实时回查 `registry` 保证人工修订即时生效且无脏状态；所有上游 LLM 调用统一捕获并返回 `502`。

- [ ] **Step 4: 运行全量后端测试验证**

Run: `.\.venv\Scripts\pytest.exe tests/ -v`  
Expected: 全部新旧测试 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/app.py tests/test_universal_api_and_ui.py
git commit -m "feat: wire UnitRegistry, custom problem intake, and live reference verification APIs"
```

---

### Task 7: 前端多单元切换、自由录题弹窗、软警告与元技能筛选 UI + 全量收口验证

**Files:**
- Modify: `src/mat139_tutor/static/index.html`
- Modify: `tests/test_universal_api_and_ui.py`（追加前端契约断言）
- Modify: `README.md`（补充通用多单元与自由录题使用说明）

**Interfaces:**
- Consumes: Task 6 全部 REST API（`/api/units*`、`/api/problems*`、`?unit_id=`、`?skill_category=`）
- Produces: 完整的通用数学证明前端体验，且保持 0 控制台错误、0 `.katex-error`、390px 移动端适配与 `student_view=1&unit=...` 严格盲法锁定。

- [ ] **Step 1: 在 `tests/test_universal_api_and_ui.py` 追加前端 UI 契约测试**

断言 `GET /` 返回的 HTML 包含：
- 顶栏单元选择器 `#unitSelect`、`＋ 自由录题 / 拍题` 入口按钮 `#openIntakeBtn`、导入单元包入口 `#importUnitInput`；
- 自由录题弹窗 `#intakeModal`（含 AI 一键/OCR 与 BYO-Chat 切换、实时 KaTeX 预览）；
- Tab 2 变体预览与 `verifyReferenceProof` 人工确认/修订按钮逻辑；
- Tab 3 `ai_generated_unverified` 软警告条渲染逻辑；
- Tab 4 `#patchSkillFilter` 与 `#patchUnitFilter` 双维筛选器；
- `student_view=1` 锁定 `unit` 参数并隐藏自由录题与单元切换器的逻辑。

- [ ] **Step 2: 运行测试确认新 UI 断言失败**

Run: `.\.venv\Scripts\pytest.exe tests/test_universal_api_and_ui.py -k "ui" -v`  
Expected: FAIL。

- [ ] **Step 3: 升级 `src/mat139_tutor/static/index.html` 与 `README.md`**

按设计文档 §6.2 逐项实现前端交互：
1. 顶栏增加 `#unitSelect`（加载 `/api/units`）、`＋ 自由录题 / 拍题` 按钮与 `导入单元包`；更新页面副标题为通用数学证明平台；更新 `copyStudentLink()` 自动携带 `&unit=${currentUnitId}`；更新 `applyStudentViewRestrictions()` 在 `student_view=1` 下锁定 `#unitSelect` 并隐藏录题/导入按钮。
2. 实现 `#intakeModal` 自由录题弹窗（支持粘贴题干实时 KaTeX 渲染、图片粘贴/上传调 `/api/problems/ocr-statement`、可选参考解答、一键调 `/api/problems/intake` 或切换 BYO-Chat 复制粘贴调 `/api/problems/intake/byo-*`），入库后自动刷新单元列表并切至 `custom_intake` 选中新题。
3. Tab 0 动态按当前单元渲染起跑线与热身题；在 `custom_intake`（无固定热身题时）渲染当前自录题的专属 `prerequisite_cards` 迷你起跑线卡片；Tab 1 开卷小抄合并展示“本题目专属前置卡片（置顶）+ 单元工具卡”，并显示折叠的 `assumptions` / `goal`。
4. Tab 2 抽检卡片展示 `domain` 徽章、`mandatory_checks` 清单、配对 `variant_problem` 参考证明预览，并在 `ai_generated_unverified` 时展示琥珀色提醒条、残留 `critic_warnings` 以及“编辑/确认参考证明严谨”操作区（调用 `PATCH /api/problems/{id}/verify-reference` 并即时刷新）。
5. Tab 3 顶部在 `reference_status === "ai_generated_unverified"` 时渲染醒目软警告条（含 `critic_warnings`），不影响正常学习与变体提交。
6. Tab 4 补丁本新增按单元与元技能大类筛选器，每张补丁卡显示元技能标签；A/B 报表支持在“全部单元 / 当前单元”间切换统计与导出。
7. 所有新增渲染区域统一调用 `renderMath()`，确保移动端 390px 布局无挤压溢出。

- [ ] **Step 4: 全量测试 + Colab 预检 + 实机 HTTP 冒烟验证**

Run:
1. `.\.venv\Scripts\pytest.exe tests/ -v`（确认原有 65 项 + 新增全部测试 100% PASS）
2. `.\.venv\Scripts\python.exe scripts/verify_colab_notebook.py`（确认输出 `OK`）
3. 单条沙箱内启动本地服务并 `curl`/Python 探测 `/api/units`、`/api/problems/intake`（离线模拟）及 `/api/analytics/metrics`（确认 `total_students == 0` 无幽灵学生），随即停止服务。

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/static/index.html README.md tests/test_universal_api_and_ui.py
git commit -m "feat: add multi-unit selector, universal problem intake modal, soft warning, and meta-skill filters"
```
