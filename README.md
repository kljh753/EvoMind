# EvoMind

**一个具备上下文工程、长期记忆和自主技能学习能力的轻量级 Agent Harness。**

EvoMind 研究一个问题。在基础模型参数不变的条件下，Agent 能否利用过去的执行经验，更好地完成下一项任务？

例如，修复一个跨会话的代码问题时，Agent 需要找回「只能修改哪几个文件」的原始约束，确认用户当前的测试偏好，再决定是否复用上一次的排查方法。EvoMind 分别用上下文、记忆和技能管理这三类信息。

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

示例为整个数据库设置累计 12 次请求、估算 0.03 美元的上限。Web 与 CLI 共享额度，重启需沿用相同参数。缺少用量回执时暂停后续请求，实际费用以供应商账单为准。

**Embedding 配置**　无需下载模型、运行向量服务或配置额外密钥。V1 使用当前会话获准访问的文本在本地构建稀疏向量，详见[长期记忆](#长期记忆)。

## 任务执行流程

1. **组装上下文。** 读取当前任务、近期对话、有效记忆和可用技能，按需恢复检查点，检查完整请求的预算。
2. **执行与观察。** 模型可以直接回答，也可以请求工具。Runtime 核对权限，记录调用和结果，将观察结果交给模型继续决策。
3. **提取与复用。** 答复保存后，按配置分别提取记忆或复盘技能。后续任务可以检索已生效的版本。一次任务可以不产生任何更新。

![任务从输入、工具调用和结果反馈，到选择性学习与后续复用的端到端流程](docs/images/end-to-end-workflow.png)

## 上下文工程

[消息适配器](src/llm/chat_adapter.py) 在同一回合内尽量保持系统指令与工具定义稳定，按顺序追加模型动作和配对的工具结果。每次请求都会重新组装，前缀能否命中缓存由模型服务决定。

![上下文工程，展示上下文来源、稳定前缀、预算控制与按需加载](docs/images/context-engineering.png)

- **Token 预算。** [发送前检查](src/context/budget.py)覆盖消息、工具声明和结果。配置上下文窗口后会预留输出空间，超限时优先裁掉最早的完整问答对。必要材料仍放不下时停止请求。
- **大结果外部化。** 授权目录工具的成功结果超过 4 KiB 时，[产物存储](src/storage/artifacts.py)保留预览和引用。在存储上限内，Agent 可以用 `read_artifact` 分页回读。
- **自适应压缩。** 默认只裁剪历史。授权历史并启用 `--compaction adaptive --expected-calls 4` 后，[压缩器](src/context/epochs.py)估计未来四次调用能否抵消摘要、重建和回读成本。摘要必须通过来源、引文和体积检查。
- **任务恢复。** 摘要保留在原会话。[任务检查点](src/context/checkpoint.py)保存目标、进度、约束原话的位置和下一步，允许同项目且获授权的会话接续。中断时结果不明的写入不会自动重放。

![上下文生命周期，展示预算判断、压缩成本与从原始证据恢复任务的路径](docs/images/context-lifecycle.png)

## 长期记忆

EvoMind 将文本记忆分为事实、偏好和经验。新库默认关闭自动记忆。启用后，[写入流程](src/memory/formation.py)根据当前用户原话提出候选，校验来源、条件和版本，再按策略提交审核或保存。项目范围、有效期、纠正和撤权决定后续能否使用该版本。

![记忆系统的写入、检索、演化、证据与存储](docs/images/memory-architecture.png)

- **混合检索。** `combined` 模式下，`memory_search` 用 BM25 和本地稀疏词向量余弦相似度分别排序，再用 [Reciprocal Rank Fusion](src/core/retrieval.py) 融合。图中的向量索引是设计目标，当前按授权候选集即时计算，没有持久化的预训练向量索引。
- **证据回溯。** [历史检索](src/memory/history.py)可在单独授权后找回未被提取的原话。`MEMORY.md` 和 `preferences.md` 是从 SQLite 生成的视图。
- **Memory Inspector。** 在记忆中心筛选条目、查看演化时间线、纠正或停用旧值。[回答引用](src/memory/citations.py)只接受本轮实际提供且仍有效的版本。模型声明引用并不能证明它对回答的因果影响。

## 技能学习

技能记录可复用的操作方法。内置、导入和从任务中学到的技能共用[版本库](src/skills/library.py)。

![技能管理器、检索器与优化器如何共享技能库和执行证据](docs/images/skill-learning.png)

1. **导入与加载。** 支持 [Agent Skills](https://agentskills.io/specification) 的文本子集，可预览 `SKILL.md`、ZIP 或目录。先匹配名称与描述，按需读取正文和资源。[导入脚本](src/skills/packages.py)只作为文本资料，不自动执行。
2. **自主复盘。** 开启 `--learn-skills` 后，[复盘器](src/skills/optimizer.py)可以额外调用模型，根据获准的工具轨迹、结果和反馈，提出创建、修改、合并或保持原状的建议。
3. **验证与回退。** [独立验证](src/skills/gate.py)在相同任务上比较候选与当前版本或无技能基线，检查答案、工具和开销。V1 支持精确答案及合成只读索引。回放通过不会获得真实验证标记。启用需人工确认，恢复旧版会生成新的待审候选。

![技能从任务经验生成候选、独立评估、启用与回退的演化流程](docs/images/skill-evolution-loop.png)

## 许可证

EvoMind 采用 [MIT 许可证](LICENSE)，© 2026 kljh753。随项目分发的前端库保留各自的许可声明，包括 [markdown-it](src/web/assets/markdown-it.LICENSE)、[KaTeX](src/web/assets/katex.LICENSE) 和 [highlight.js](src/web/assets/highlight.LICENSE)。
