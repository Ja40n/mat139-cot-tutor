# UTM MAT139H5 个性化思维蒸馏与补丁教学实验系统

面向 **UTM MAT139H5（无穷级数收敛/发散证明）** 的 1–5 人受控实验平台：通过三层主动采集（文本/LaTeX 实时预览 + iPad/鼠标手写画板撤销与擦除前快照 + 真草稿纸拍照/Ctrl+V 截图识别）捕获学生原有思路，支持 **Google Colab 低显存 GPU（T4 16G / L4 24G）4-bit QLoRA + 迭代式 DPO 训练**与 **BYO-Chat 零 API 网页手动桥接**双模式，最终以“思维 Diff + If-Then 补丁 + 双栏对照 + 变体迁移测验 + A/B 实验数据报表”形成完整研究闭环。

## 1. 一键启动（Windows，零独显要求）

```powershell
# 直接运行一键脚本（自动检查虚拟环境、生成 .env 并打开浏览器）
.\start.ps1
```

或手动启动：
```powershell
.\.venv\Scripts\python.exe -m mat139_tutor.app
# 浏览器打开 http://127.0.0.1:8000
```

## 2. API Key 与零成本桥接说明

- **Live API 模式**（推荐 Google AI Studio Gemini API Key，同时覆盖视觉识图、初筛与强推理严判）：复制 `.env.example` 为 `.env` 并填入 `LLM_API_KEY`；
- **离线模拟模式**：不填 Key 即可直接打开网页体验完整交互；
- **BYO-Chat 零 API 桥接模式**（Tab 2 右侧）：一键复制 Prompt 粘贴到你已有的 ChatGPT / Gemini 网页版，再把返回的 JSON 贴回导入，零额外 API 费用即可跑通小实验。

## 3. 实验主导者 1 小时提前复习手册

在开始给朋友做实验前，强烈建议先花 45–60 分钟读一遍 [docs/mat139-reviewer-cheat-sheet.md](docs/mat139-reviewer-cheat-sheet.md)，里面整理了 MAT139H5 六大级数判别法全部必写前提与 10 大 AI 伪证陷阱，帮你一眼把关抽检质量。

## 4. 完整 1–5 位朋友 A/B 受控实验操作流

0. **零基础起跑线（Tab 0，5 分钟速热）**：若朋友完全零基础，先过一遍 3 个底层定义、2 把基准尺子、6 张判别法工具卡（只给前提与结论，不塞死板套路）和 4 道 1 分钟热身小测；热身答错的盲区会自动沉淀进初始画像。
1. **学生采集（Tab 1）**：选学生 ID（如 `friend_01`），完成 3–10 道核心级数证明题（支持文字/公式实时预览、手写画板自动记停顿与擦除前快照、手机拍真草稿纸上传或 Ctrl+V 粘贴截图；随时可点开**开卷定理小抄**，后台静默记录 `theorem_peek` 翻卡轨迹），每题后回答 1 分钟追问与微探针。
2. **训练或桥接（二选一）**：
   - **完整 Colab 训练**：导出 `student_bundle.zip` 传至 Google Drive，打开 `colab/train_and_generate.ipynb` 在 T4/L4 GPU 上一键运行，下载 `outputs/teaching_bundle.zip` 导回 Tab 2；
   - **零等待快速体验 / BYO-Chat**：点顶部“本地模拟生成教学包”，或在 Tab 2 使用 BYO-Chat 粘贴 ChatGPT/Gemini 网页版 JSON。
3. **主导者零伪证抽检（Tab 2）**：逐题审核模型思维链并标记是否严谨无伪证。
4. **实验组 vs 对照组教学与变体测验（Tab 3）**：
   - 实验组展示思维 Diff + If-Then 补丁 + 双栏对照 + 遮罩回填；
   - 对照组严格屏蔽补丁与 Diff，仅展示标准参考证明；
   - 两组均需独立提交**同补丁变体迁移题**证明（自动计时与严谨判定）并填写 1–5 分主观贴合度评分。
5. **思维补丁本与 A/B 报表导出（Tab 4）**：支持一键打印个人《MAT139 思维补丁卡》，查看实验组 vs 对照组通过率、净提升（Transfer Lift）、零伪证率与平均 KL，并一键导出 CSV / Markdown 实验报告。

## 5. 自动化测试与 Colab 静态自检

```powershell
# 全量单元测试与端到端测试
.\.venv\Scripts\pytest.exe -v

# Colab Notebook AST 语法与模块符号静态自检
.\.venv\Scripts\python.exe scripts\verify_colab_notebook.py
```
