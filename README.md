# EvoMind

**一个具备上下文工程、长期记忆和自主技能学习能力的轻量级 Agent Harness。**

EvoMind 研究一个问题。在基础模型参数不变的条件下，Agent 能否利用过去的执行经验，更好地完成下一项任务？

例如，修复一个跨会话的代码问题时，Agent 需要找回「只能修改哪几个文件」的原始约束，确认用户当前的测试偏好，再决定是否复用上一次的排查方法。EvoMind 分别用上下文、记忆和技能管理这三类信息。

2026 年 12 月 14 日的 [LongMemEval-S 记忆问答](#longmemeval-s)中，EvoMind 答对 **413 / 500 道（82.6%）**。该次评测使用 DeepSeek Flash 作答和判分。

[快速开始](#快速开始) · [执行流程](#任务执行流程) · [上下文工程](#上下文工程) · [长期记忆](#长期记忆) · [技能学习](#技能学习)

## 核心特性

| 要解决的问题 | EvoMind 的做法 |
| --- | --- |
| 长任务压缩后，怎样保留最初的约束？ | 检查点保存原话位置。恢复任务后，Agent 在写入或执行代码前必须回读约束。 |
| 一条回答究竟引用了哪段记忆？ | 回答下方区分「已提供」和「已引用」，可展开查看具体版本、核对来源、纠错或反馈。 |
| 从一次成功中学到的方法，换个任务还管用吗？ | 从工具轨迹和反馈生成候选技能，在独立任务中与当前版本对照。审核期间仍使用原版本。 |

## 整体架构

[Web](src/web/server.py) 与 [CLI](src/__main__.py) 共用 [`run_turn`](src/core/chat.py) 入口。统一的 [Agent Runtime](src/core/runtime.py) 负责模型决策、工具分派、结果配对和终止判断。三个核心系统从同一份 [SQLite 事件账本](src/storage/store.py) 读取各自获准使用的记录。

![EvoMind 总体架构，展示统一运行时、上下文、记忆、技能与共享存储之间的关系](docs/images/overall-architecture.png)

## 快速开始

需要 **Python 3.11+** 和 Git。基础安装只依赖 PyYAML。下面的离线演示无需 API Key。

```sh
git clone https://github.com/kljh753/EvoMind.git
cd EvoMind
python -m venv .venv
```

在 Windows PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 中执行 `source .venv/bin/activate`。激活环境后，在仓库根目录运行以下命令。

```sh
python -m pip install -e .
python examples/v1_demo.py
python -m evomind --db private/demo.sqlite3 web --port 0
```

[演示脚本](examples/v1_demo.py) 用预设模型动作演示记忆纠错、跨会话续作、文件修复和技能改版。它会真实修改临时文件，默认只回读文件，配置隔离环境后才执行单元测试。

打开终端打印的 `http://127.0.0.1:端口`，即可查看本机单用户 Web 界面，管理会话、记忆和技能。按 Ctrl+C 停止服务。需要对话时，选择下面的离线回放或 DeepSeek。

### 离线回放

```sh
python -m evomind --db private/demo.sqlite3 --session demo chat --profile research --replay examples/chat-replay.json "项目 E17 关联哪篇论文？"
```

[回放文件](examples/chat-replay.json) 提供模型动作，Runtime 实际调用本地 `get_project` 工具。示例索引中，`E17` 对应的论文编号是 `P19`。

### 使用 DeepSeek

将 `DEEPSEEK_API_KEY` 设为环境变量，或将 [`.env.example`](.env.example) 复制为 `.env`，在本机填入密钥。[模型适配器](src/llm/deepseek_transport.py) 使用 `deepseek-flash`。联网时，对话、选中的上下文和工具结果可能发送给 DeepSeek 并产生费用。

**启动 Web**

```sh
python -m evomind --db private/live.sqlite3 web --deepseek --budget-usd 0.03 --max-requests 12 --port 0
```

**使用 CLI**　停止 Web 后可复用同一个数据库。输入 `/exit` 退出连续对话，再查询用量。

```sh
python -m evomind --db private/live.sqlite3 chat --deepseek --budget-usd 0.03 --max-requests 12
python -m evomind --db private/live.sqlite3 usage
```

示例为整个数据库设置累计 12 次请求、估算 0.03 美元的上限。Web 与 CLI 共享额度，重启需沿用相同参数。按需发起的记忆提取请求也计入额度。缺少用量回执时暂停后续请求，实际费用以供应商账单为准。

**Embedding 配置**　默认在本机用获准文本构建稀疏向量，无需额外服务。可选用 `python -m pip install -e ".[semantic]"` 安装 CPU 依赖，将环境变量 `EVOMIND_EMBEDDING_DIR` 指向可信的本地模型目录。英文示例为 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)，目录需包含同一版本的 `tokenizer.json` 和重命名为 `model.onnx` 的 `onnx/model_quint8_avx2.onnx`。程序不会自动下载模型。

## 任务执行流程

1. **组装上下文。** 读取当前任务、近期对话、有效记忆和可用技能，按需恢复检查点，检查完整请求的预算。
2. **执行与观察。** 模型可以直接回答，也可以请求工具。Runtime 核对权限，记录调用和结果，将观察结果交给模型继续决策。
3. **提取与复用。** 完整答复保存后，系统按需提取记忆。启用技能学习时还可复盘工具轨迹。后续任务可以检索已生效的版本。

![任务从输入、工具调用和结果反馈，到选择性学习与后续复用的端到端流程](docs/images/end-to-end-workflow.png)

## 上下文工程

[消息适配器](src/llm/chat_adapter.py) 在同一回合内尽量保持系统指令与工具定义稳定，按顺序追加模型动作和配对的工具结果。每次请求都会重新组装，前缀能否命中缓存由模型服务决定。

![上下文工程，展示上下文来源、稳定前缀、预算控制与按需加载](docs/images/context-engineering.png)

- **历史与预算。** [组装器](src/context/builder.py)优先保留近期用户原话。长回复可取首尾，避免跳过更正又带回旧要求。[发送前检查](src/context/budget.py)覆盖消息、工具定义和回执，必要内容放不下时停止请求。
- **可恢复压缩。** 窗口紧张时，已读的旧文件或网页可以缩成预览，保留路径、行号或 URL。`read_artifact` 能在本轮分页回读原回执，无需重新访问网页。授权目录工具的成功回执超过 4 KiB 时，[产物存储](src/storage/artifacts.py)在容量上限内保留快照。
- **自适应压缩。** 默认不调用模型生成摘要。授权历史并启用 `--compaction adaptive --expected-calls 4` 后，[压缩器](src/context/epochs.py)估算四次调用能否抵消摘要生成、重建和回读成本。滚动更新优先保留用户约束、近期更正和有原文依据的决策、否决原因与失败记录。
- **任务进度。** 对当前任务说「继续」，[运行时](src/context/work.py)从 SQLite 回执恢复最近的写入、失败和退出码。历史和目录均获授权时，可按编号回读旧结果。再次读取文件或运行隔离测试时，系统比对对应快照的哈希，标出变化。
- **跨会话接续。** [检查点](src/context/checkpoint.py)保存目标、约束、进度与下一步。同项目且获授权的其他会话可用「继续任务 #编号」接续。长笔记按需加载。写入或执行前必须回读并核实用户约束原文，中断后不会自动重放写入。

可运行 `python benchmarks/run_context_replay.py --recovery`，用[离线回放](benchmarks/run_context_replay.py)检查原始证据能否找回、文件变化能否识别，以及撤权后能否阻止回读。

![上下文生命周期，展示预算判断、压缩成本与从原始证据恢复任务的路径](docs/images/context-lifecycle.png)

## 长期记忆

Web 和 CLI 内置长期记忆，保留事实、偏好和经验。主模型在回答时判断本轮信息是否值得复用，省略“我”的表达也能进入候选流程。完整答复落库后，系统最多再发起一次[无工具提取](src/memory/formation.py)，只从本轮用户原话取证。同一作用域内最多提供 16 个可用主题及其条件供匹配。

系统逐条核对原文、否定、条件和版本。证据充分的独立信息可以自动保存，存疑或冲突的内容留在记忆中心待确认。可逐条纠正、停用、恢复或遗忘。跨会话读取历史原文仍须单独授权。Web 的「本轮选项 → 仅用当前对话发送」只对这次发送生效，保留本地对话记录。旧库曾明确关闭记忆时，原记忆会停用，历史授权会暂停。

![记忆系统的写入、检索、演化、证据与存储](docs/images/memory-architecture.png)

- **混合检索。** 系统自动提供相关背景，模型也能按需查询。`memory_search` 用 [Reciprocal Rank Fusion](src/core/retrieval.py) 融合 BM25 和向量相似度。配置[本地语义模型](src/core/semantic.py)后，长期记忆和获准历史都支持句向量检索。先过滤权限再编码，向量不写入数据库。
- **索引复用。** Web 在启动和记忆整理后预计算最近作用域的无条件记忆，CLI 在首次检索时构建。每次检索都重新核对权限、有效期与版本。候选集不变时复用 BM25 和文档向量，变化时更新统计量并只复用输入完全相同的 ONNX 批次。索引仅驻留在进程内，超出容量仍检索全部候选。用 `python benchmarks/run_retrieval_latency.py --size 1000 --passes 3` 可在临时库测量首次、重复和改写后的查询耗时。
- **时间与变化。** [时间线索](src/memory/timeline.py)以发言日期解释“昨天”“上个月”等表达。模型可用 [`memory_history`](src/memory/policy.py) 按主题、时间和适用条件查版本。变化原因须能在当前获准读取的用户原文中核对。
- **证据回溯。** [历史检索](src/memory/history.py)可在单独授权后找回未被提取的原话。`MEMORY.md` 和 `preferences.md` 是从 SQLite 生成的视图。
- **Memory Inspector。** 在记忆中心筛选条目、展开时间线或查看演化关系图。实线连接长期版本，虚线标出单次例外和到期事件。点击节点可核对当时的值、变化原因及获准原话。[回答引用](src/memory/citations.py)只接受本轮实际提供且仍有效的版本。模型声明引用并不能证明它对回答的因果影响。

运行 `python benchmarks/run_memory_writes.py --details` 可在内存库回放 [200 条合成输入](benchmarks/run_memory_writes.py)，查看候选、实际写入、漏记、误记与请求开销。模型判断和提取结果均为预设，用于检查写入流程，无法衡量真实模型的判断能力。

运行 `python examples/memory_evolution.py` 可在临时库中[离线演示](examples/memory_evolution.py)周报接收时间的变化。打开终端显示的 `/memory` 地址，点击「演化关系图」，用左右方向键逐个查看事件。示例使用合成对话和脚本回放，无需 API Key。按 Ctrl+C 退出后清理临时库。

![记忆演化关系图，展示四个周报时间版本、单次例外、到期事件及变化依据](docs/images/memory-evolution.png)

### LongMemEval-S

2026 年 12 月 14 日，EvoMind 在 [LongMemEval-S 清洗版](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)上完成一次全量运行。每题独立建库，批量提取记忆，再从长期记忆和获准的历史原文中[检索证据](src/memory/recall.py)。作答模型只看到问题、提问时间和最多 48 KiB 的证据。参考答案仅用于判分。

| 题型 | 答对 / 总数 | 准确率 |
| --- | ---: | ---: |
| 单会话 · 用户信息 | 70 / 70 | 100.0% |
| 单会话 · 助手回复 | 50 / 56 | 89.3% |
| 单会话 · 用户偏好 | 24 / 30 | 80.0% |
| 知识更新 | 71 / 78 | 91.0% |
| 时间推理 | 103 / 133 | 77.4% |
| 跨会话推理 | 95 / 133 | 71.4% |
| **合计** | **413 / 500** | **82.6%** |

- **开发集之外。** 排除早期调试用过的 30 道题，剩余 470 道题答对 390 道（83.0%）。
- **检索与拒答。** 按是否有答案划分全量题集，470 道可回答题中有 463 道在检索排名前五的会话中命中至少一个标注会话（Hit@5 为 98.5%）。30 道应拒答题中有 26 道判对。
- **主要难点。** 87 道错题中有 68 道涉及时间推理或跨会话推理。

筛选、作答和判分分别调用 `deepseek-flash`，均关闭思考模式。判分使用 [LongMemEval 官方提示模板](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py)。裁判与作答模型相同，分数与使用 GPT-4o 裁判的结果不能直接比较。本次未设对照组，准确率反映整条问答流程，无法单独量化长期记忆的增益。

<details>
<summary>复现步骤与运行开销</summary>

在仓库根目录执行 `python -m pip install -e ".[semantic]"`。按下表将文件放入 `private/longmemeval/`，由[评测适配器](src/evaluation/longmemeval.py)核对 SHA-256。数据、评分脚本和模型权重均需另行下载。

| 相对路径 | 来源 |
| --- | --- |
| `assets/longmemeval_s_cleaned.json` | [LongMemEval 清洗版数据集](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json) |
| `assets/evaluate_qa.py` | [Di Wu 等人的评分脚本](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py)，只读取模板 |
| `model/tokenizer.json` | [all-MiniLM-L6-v2 分词器](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json) |
| `model/model.onnx` | [all-MiniLM-L6-v2 的 AVX2 量化模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx)，下载后重命名 |

先运行[离线检查](benchmarks/run_longmemeval.py)，无需 API Key。

```sh
python benchmarks/run_longmemeval.py --root private/longmemeval --split full
```

确认允许向 DeepSeek 发送评测材料并产生费用后，配置 `DEEPSEEK_API_KEY`，再执行以下命令。运行器对同一运行目录累计限制费用和请求数，支持断点续跑。

```sh
python benchmarks/run_longmemeval.py --root private/longmemeval --split full --run memory-v3 --execute --workers 4 --budget-usd 5 --max-requests 1800
```

本次使用 Python 3.13.5、NumPy 2.5.5、ONNX Runtime 1.32.0、Tokenizers 0.23.3，分组种子为 `20261213`。4 路并发耗时约 2 小时 36 分，1,500 次请求全部成功。输入 9,508,355 Token，输出 331,809 Token，按当时费率估算约 2.76 美元。模型版本、费率和硬件会影响复跑结果。

完成后，在 `private/longmemeval/runs/memory-v3/full/` 中查看 `results.csv`（逐题回答与判分）、`report.json`（汇总与证据）和 `failures.json`（错题）。

</details>

## 技能学习

技能记录可复用的操作方法。内置、导入和从任务中学到的技能共用[版本库](src/skills/library.py)。

![技能管理器、检索器与优化器如何共享技能库和执行证据](docs/images/skill-learning.png)

1. **导入与加载。** 支持 [Agent Skills](https://agentskills.io/specification) 的文本子集，可预览 `SKILL.md`、ZIP 或目录。先匹配名称与描述，按需读取正文和资源。[导入脚本](src/skills/packages.py)只作为文本资料，不自动执行。
2. **自主复盘。** 开启 `--learn-skills` 后，[复盘器](src/skills/optimizer.py)跳过常规的单次读取，对用户纠正、多步操作和失败恢复等轨迹最多追加一次模型判断。模型可创建、局部修订、合并技能或放弃修改。修订沿用运行版本的匹配条件和工具范围，拒绝候选后仍可从原版本继续改进。
3. **验证与回退。** [独立验证](src/skills/gate.py)逐题对照候选与运行版本或无技能基线。分组题集覆盖能力保持、错误修复、未见任务和相似负例。验证器只在被测技能排名第一时提供正文，记录推荐、送达与答题结果。日常任务中，模型自主选择读取的行为由 `read_skill` 回执单独记录。候选必须全对，逐题请求数、工具数、Token 和峰价估算费用均不能增加。启用需人工确认，恢复旧版会生成新的待审候选。

运行 `python benchmarks/run_skill_replay.py` 可离线复现复盘筛选、步骤修订和误推荐反例。加 `--content-only` 可对照仅检查技能正文的结果。脚本使用临时库和预设回复，不能证明真实模型的泛化收益。CLI 的 `skill validate` 兼容原有正文验证数组，分组格式及来源隔离规则见[题集校验](src/skills/suites.py)和[可执行样例](tests/test_skill_gate.py)。回放不会授予真实验证标记。

![技能从任务经验生成候选、独立评估、启用与回退的演化流程](docs/images/skill-evolution-loop.png)

## 许可证

EvoMind 采用 [MIT 许可证](LICENSE)，© 2026 kljh753。随项目分发的前端库保留各自的许可声明，包括 [markdown-it](src/web/assets/markdown-it.LICENSE)、[KaTeX](src/web/assets/katex.LICENSE) 和 [highlight.js](src/web/assets/highlight.LICENSE)。
