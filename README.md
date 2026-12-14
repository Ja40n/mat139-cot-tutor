# UTM MAT139H5 个性化思维蒸馏与补丁教学实验系统

面向 **UTM MAT139H5（无穷级数收敛/发散证明）** 的 1–5 人受控实验原型：通过三层主动采集（含手写画板与草稿纸拍照识别）捕获学生原有思路，在 Google Colab 低显存 GPU（T4 16G / L4 24G）上完成 4-bit QLoRA + 错峰采样迭代式 DPO 训练，最终以“思维 Diff + If-Then 补丁 + 想通到规范书写双栏对照 + 变体迁移题（含对照组开关）”反哺给学生。

## 1. 本地快速启动（零独显要求）

```powershell
# 1) 激活虚拟环境（首次需 pip install -e ".[dev]"）
.\.venv\Scripts\Activate.ps1

# 2) 配置 API Key（不配置也可直接以“离线模拟模式”体验全流程）
Copy-Item .env.example .env
# 编辑 .env，填入 Google AI Studio Gemini API Key 或 OpenAI/OpenRouter Key

# 3) 启动本地 Web 实验台
python -m mat139_tutor.app
```

浏览器打开 `http://127.0.0.1:8000` 即可使用。

## 2. API Key 配置说明

推荐使用 **Google AI Studio 的 Gemini API Key**（一个 Key 同时覆盖视觉草稿纸识别、初筛和强推理步骤级裁判）：

```env
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_FAST_MODEL=gemini-2.5-flash
LLM_STRONG_MODEL=gemini-2.5-pro
LLM_VISION_MODEL=gemini-2.5-flash
```

## 3. 完整 1–5 位朋友受控实验操作流

1. **学生采集（Tab 1）**：输入学生 ID（如 `friend_01`），让朋友做 3–10 道核心题（支持文字/LaTeX、iPad 网页手写画板、或手机拍真草稿纸上传识别），做完每题回答 2 分钟卡点追问与微探针。
2. **导出数据包**：点击右上角 **导出 `student_bundle.zip`**，将其与本项目文件夹一起上传到 Google Drive（`/content/drive/MyDrive/mat139-cot-tutor/`）。
3. **Colab 云端训练**：在 Google Colab 打开 `colab/train_and_generate.ipynb`，选 T4/L4 GPU，填入 API Key 并依次运行所有单元格，等待 20–60 分钟后从 Google Drive 下载 `outputs/teaching_bundle.zip`。
   - *快速演示*：若想先在本地零等待体验全流程，可直接点右上角 **本地快速模拟生成教学包**。
4. **主导者零伪证抽检（Tab 2）**：上传 `teaching_bundle.zip`，你作为提前复习过 MAT139 级数证明的主导者逐题抽检，标定是否严谨无伪证。
5. **实验组 vs 对照组教学与变体小测（Tab 3）**：
   - 实验组选 **实验组（思维 Diff + 补丁）**，看最小改动、双栏对照并完成遮罩回填与同补丁变体题；
   - 对照组选 **对照组（仅标准参考证明）**，对比两组在同补丁变体迁移题上的独立完成率。

## 4. 运行自动化测试

```powershell
.\.venv\Scripts\pytest.exe -v
```
