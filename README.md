# IssueTriage · GitHub Issue 分诊台

一个开源的 GitHub Issue 分诊 MVP：新 issue 进来后，规则先初筛，模型给出 Top-3 标签建议，同时找相似历史 issue，最后由维护者确认。

> 仓库：<https://github.com/Liu-Ganxiang/issue-triage>

> 只提供标签候选和相似旧帖，不自动修改 GitHub；最终由维护者确认。

![分诊台](docs/screenshot-triage.png)

## 使用场景（当前形态）

一个开源仓库每天新增几十条 issue，维护者通常要判断：这是 bug、功能建议、文档问题还是使用提问？以前有没有人提过？这个问题该由谁跟进？

这个项目把这段“第一遍阅读”做成一个本地辅助工具：

1. 维护者打开 Streamlit 页面，选择一条 issue（当前演示用的是固定测试集中的历史 issue）；
2. 页面并排显示：**规则初筛结果、模型 Top-3 标签与置信度、3 条相似历史 issue**；
3. 维护者自己判断，点“确认分诊”；确认结果写入本地 `data/feedback.jsonl`。

例如测试集里的 `gradio#13982`：规则和模型都指向 bug，相似历史里能找到相关讨论；维护者可以据此贴标签或找到旧帖。

**当前边界：**这是一个本地 Streamlit 原型/评估工具，**还没有接入 GitHub App 或 Webhook**。它不会自动监听新 issue、不会自动获取仓库数据、不会写回或关闭 issue；GitHub 上的仓库只是代码和演示截图，不是部署好的在线服务。要变成真实工作流，下一步才是部署 demo，或用 GitHub Actions 在新 issue 出现时生成一条“标签建议 + 相似旧帖”的评论，仍由人确认。

## 这个项目能做什么

- **规则初筛**：命中的关键词会直接显示，例如“error / bug / broken / fail”，规则没命中会标黄回退。
- **模型建议**：TF-IDF（词 + 字符 n-gram）+ 逻辑回归，给出 Top-3 标签与置信度。
- **相似历史 issue**：TF-IDF 余弦相似度，返回 Top-3 相似 issue、标签、状态和链接。
- **人工确认**：维护者可采纳或修改建议；确认结果写入 `data/feedback.jsonl`，为后续规则/模型改进留下数据。
- **亲手验一验**：从 122 条未参与训练的测试 issue 中自选/随机抽 10 条，先看预测，再揭晓维护者历史标注，计算所选样本的模型/规则准确率。
- **数据样本页**：并排查看 GitHub API 原始响应与处理后记录，可按仓库/标签筛选 610 条样本并下载 CSV/JSONL。
- **规则 vs 模型对比**：规则 baseline 与模型使用同一测试集，确认模型是否真的比规则更好。
- **小实验**：标题 vs 标题+正文；跨仓库迁移；相似检索弱评估。
- **模型错误样例**：便于解释标签歧义、仓库术语差异和模型边界。

页面截图：

| 模型评估 | 实验对比 |
|---|---|
| ![模型评估](docs/screenshot-evaluation.png) | ![实验对比](docs/screenshot-experiments.png) |

![官方原始响应与处理后数据](docs/screenshot-dataset.png)

“亲手验一验”页面（自选 8 条测试样本，揭晓后的样子）：

![亲手验一验](docs/screenshot-verify.png)

## 数据

| 项目 | 内容 |
|---|---|
| 来源 | GitHub 公开仓库 `gradio-app/gradio`、`scikit-learn/scikit-learn` 的 issue（不含 Pull Request） |
| 标签映射 | `bug`/`Bug` → `bug`；`enhancement`/`Enhancement` → `enhancement`；`docs/website`/`Documentation` → `documentation`；`Question`/`question` → `question` |
| 样本筛选 | 只保留目标四类中**恰好一个**标签的 issue，形成单标签基准 |
| 样本量 | **610** 条：bug 196 / enhancement 174 / documentation 142 / question 98 |
| 训练/测试 | 488 / 122，按标签分层随机划分，`random_state=42` |
| 数据文件 | `data/processed/issues.jsonl`；`data/raw/` 为原始 API 快照（仅本地演示用） |
| 个人信息 | 处理后的数据不含用户名/头像；仅保留标题、正文、标签、状态、链接 |
| 标注性质 | 标签来自仓库维护者；**不是绝对真理**，存在标签噪声、多标签、事后改标签等情况 |

复现下载：`python scripts/fetch_issues.py`（可选设置 `GITHUB_TOKEN` 提高 GitHub API 限额；未登录每小时 60 次请求）。

## 结果（固定测试集）

| 方法 | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---|
| 规则 baseline | 0.680 | 0.625 | 90.2% 的样本命中规则；命中样本准确率 74.5% |
| 模型：只用标题 | 0.697 | 0.697 | 标题里往往缺少问题细节 |
| **模型：标题 + 正文** | **0.877** | **0.868** | 词 + 字符 TF-IDF → 逻辑回归，类别加权 |

逐类别（标题 + 正文）：

| 类别 | Precision | Recall | F1 | 测试样本 |
|---|---:|---:|---:|---:|
| bug | 0.902 | 0.949 | 0.925 | 39 |
| enhancement | 0.821 | 0.914 | 0.865 | 35 |
| documentation | 0.957 | 0.786 | 0.863 | 28 |
| question | 0.842 | 0.800 | 0.821 | 20 |

规则 baseline 的偏差很有代表性：**bug 召回 0.97，但 question 召回只有 0.20、enhancement 召回 0.51**。规则容易命中“error/bug”等显式词，但遇到“这个该怎么配置”“能不能加个功能”就变弱；模型正好补上这一类。

### 跨仓库迁移（只比较两个仓库共有的 bug / enhancement / documentation）

| 训练 → 测试 | Accuracy | Macro-F1 | Documentation F1 |
|---|---:|---:|---:|
| gradio → scikit-learn | 0.702 | 0.608 | 0.290 |
| scikit-learn → gradio | 0.554 | 0.473 | 0.061 |

结论：**同仓库随机划分的 87.7% 不能直接当成“通用分诊能力”**。换一个仓库后性能下降，说明模型部分学到了仓库的模板、术语和标签习惯，而不是纯粹理解问题语义。

### 相似 issue 检索

- Top-5 相似 issue 与查询同标签的比例：**68.4%**。
- 这是**弱代理指标**，不是“重复 issue 检测准确率”；真正判重需要人工标注的 duplicate 对。

## 项目结构

```text
issue-triage/
├─ app.py                  # Streamlit 分诊台
├─ triage/
│  ├─ config.py            # 标签映射、路径、仓库配置
│  ├─ data.py              # 数据清洗、标签归一、固定分层划分
│  ├─ rules.py             # 可解释关键词规则（baseline）
│  ├─ modeling.py          # TF-IDF + 逻辑回归、评估、跨仓库实验
│  └─ retrieval.py         # 相似 issue 检索
├─ scripts/
│  ├─ fetch_issues.py      # 重新从 GitHub API 下载数据
│  ├─ prepare_data.py      # raw → processed
│  └─ train_evaluate.py    # 跑 baseline、写 metrics.json
├─ tests/                  # 规则、数据契约、模型、检索的 pytest
├─ data/
│  ├─ raw/                 # GitHub API 原始快照
│  ├─ processed/           # 610 条清洗后的 jsonl + summary.json
│  └─ feedback.jsonl       # 运行时由“确认分诊”生成
├─ artifacts/metrics.json  # 所有评估结果（含错误样例）
├─ docs/                   # 运行截图
├─ requirements.txt
└─ README.md
```

## 本地运行

环境：Python 3.11+（本项目在 Python 3.11.9 上测试）。**不要把 venv 放在 OneDrive 同步目录里**，实测安装/pip 会非常慢；可以把虚拟环境放到其他盘，并不要提交到 Git：

```powershell
cd issue-triage
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts\prepare_data.py       # 已包含 processed 数据，可跳过
python scripts\train_evaluate.py     # 生成 artifacts/metrics.json
streamlit run app.py                 # 浏览器打开 http://localhost:8501
```

直接看数据样本页：`http://localhost:8501/?tab=data`。

直接看“亲手验一验”：`http://localhost:8501/?tab=verify`。

如果本机已经建好虚拟环境，直接激活后运行 `streamlit run app.py` 即可。Playwright 仅用于截图/UI 冒烟验证，运行应用本身不需要它。

## 测试

```powershell
python -m pytest
```

当前：**15 passed**。覆盖规则命中、数据标签映射、清洗、数据契约、固定划分、Top-3 概率、模型优于规则、相似检索排除自身。

## 方法与边界

- **为什么先做规则**：在类别少、关键词清楚时，规则更便宜、可解释；本项目先用规则做 baseline，再让模型给出补充建议。
- **模型不是最终决定**：模型只给 Top-3 与置信度；最终标签由维护者确认；没有自动写回 GitHub。
- **标签不是标准答案**：维护者也会把“文档 CI 失败”记成 bug、把“用法提问”记成 enhancement；模型错误样例展示了这些边界。
- **数据泄漏风险**：随机分层划分可能让近似重复 issue 同时落入训练/测试；更严格的做法是按时间/组划分、去重后再评估。MVP 未做，作为已知局限写明。
- **跨仓库偏差**：Question 仅来自 scikit-learn、Documentation 大多来自 Gradio，跨仓库结论受采样影响。
- **相似 ≠ 重复**：TF-IDF 相似度只是词面相似；语义改写、截图缺失、堆栈不同都可能误判。
- **规模**：610 条用于演示；真实 GitHub 仓库有数万 issue，需要更多标注、去重和工程化。

## 后续可做

1. **重复 issue 检测**：人工标注 duplicate 对或利用 `duplicate` 标签，评估 Precision/Recall@K。
2. **多标签分类**：保留多标签 issue（目前有 29 条被剔除），改用多标签模型。
3. **GitHub 写回**：仅在测试仓库、人工确认后调用 API 添加标签/评论；MVP 故意不做，避免误操作。
4. **时间/分组划分**：按创建时间或文本近重复分组，检验模型泛化。
5. **LLM 对照**：用大模型做 zero-shot/few-shot 标签建议，与轻量 TF-IDF 模型比对成本、延迟和准确率。

## 数据与代码声明

- 代码：本项目为个人实践 MVP，可自由修改；依赖库遵循各自开源协议。
- 数据：issue 文本来自公开 GitHub 仓库，仅用于学术演示；标签与文本版权归原仓库贡献者/维护者；不包含 token 或私有数据；`data/raw` 仅保留公开 API 响应。
- 这不是 GitHub 官方产品，也不代表任何仓库维护者的意见。
