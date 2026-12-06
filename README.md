# MiniNL2SQL

基于单卡训练强化学习的 NL2SQL Agent：从零搭建 SQL 执行环境、实现多轮工具交互 Agent，并通过 RL（GRPO/PPO）优化其能力，最终以完整实验报告验证 RL 的真实收益。

## 项目总览

本项目按 5 个阶段递进推进，每个阶段有明确的目标、范围和交付物。前一阶段的交付物是后一阶段的输入。

```
阶段 1: SQL 执行环境
    └── 交付: SQL Tool（可被 Python 调用）
阶段 2: 基础 Agent（无 RL）
    └── 交付: 多轮工具交互的 NL2SQL Agent
阶段 3: RL Environment
    └── 交付: 可采集 RL 训练轨迹的环境
阶段 4: RL Training
    └── 交付: 经过 RL 优化的 NL2SQL Agent（Checkpoint）
阶段 5: 评估与实验分析
    └── 交付: 完整实验报告
```

***

## 模型对比与实验矩阵

在进入 5 个阶段之前，先固定整条链路上要对比的模型版本。所有版本共用同一套 SQL Tool 与评测集，只有训练方式不同，以保证对比公平。

**0. Base Model 摸底**

- 先直接评估 base model 的 SQL 能力（零样本 / few-shot 生成 SQL 并执行）
- 根据摸底结果决定后续是否统一引入 SQL SFT：能力已足够则统一不用，能力不足则统一用同一份 SQL SFT 权重作为起点
- 该决定一旦确定，M1\~M4 保持一致，避免引入额外变量

**模型版本**：

- **M1**：base model（+ SQL SFT），直接评估，不做 Agent 训练——纯 SQL 生成能力基线
- **M2**：base model（+ SQL SFT）+ Agent SFT——掌握多轮工具交互
- **M3**：base model（+ SQL SFT）+ Agent SFT + GRPO——在 Agent SFT 基础上做 RL
- **M4（可选）**：base model（+ SQL SFT）+ GRPO——跳过 Agent SFT，直接 RL

**对照关系**：

| 对比           | 说明                             |
| ------------ | ------------------------------ |
| M1 vs M2     | Agent 化（多轮工具交互）带来的收益           |
| M2 vs M3     | RL 在 Agent 基础上的增益              |
| M2 vs M4（可选） | Agent SFT 是否必要，即 RL 能否直接补上交互能力 |

***

## 目录结构

```Markdown
MiniNL2SQL/
├── README.md                        # 项目说明与 5 个阶段路线
├── .gitignore                       # 忽略 data/、model/、third_party/
├── src/                             # 项目源码，按 5 个阶段递进
│   ├── database/                    # 阶段 1：SQLite 连接与 Schema 抽取
│   ├── tools/                       # 
│   ├── agent/                       # 阶段 2：多轮工具交互 NL2SQL Agent
│   ├── environment/                 # 阶段 3：gym 风格 RL Environment
│   ├── data/                        # 阶段 4：SFT / RL 训练数据构建
│   └── utils/                       # 通用工具
├── configs/                         # 模型、环境与训练配置
├── scripts/                         # 训练 / 评估启动脚本
├── tests/                           # 单元测试与验收用例
├── data/                            # Spider 数据集（git 忽略）
│   ├── raw/                         # 原始 json / gold sql / 数据库文件
│   └── processed/                   # 预处理后的训练与评测数据
├── model/Qwen/                      # 本地 Qwen 权重与 tokenizer（git 忽略）
└── third_party/                     # 参考仓库（git 忽略）
    ├── spider-master/               # 数据集与官方评测脚本
    ├── miniLLM-master/              # 技术参考 1：Agentic SFT + Outcome-based GRPO
    ├── text2sql-agent-rl-main/      # 技术参考 2：Agentic SFT + Interactive GRPO
    └── text-to-sql-agent-main/      # Agent 架构参考
```

<br />

***

## 阶段 1：搭建 SQL 执行环境

**目标**：为 Agent 提供一个安全、可靠、可编程调用的 SQL 执行底座。

**内容**：

- SQLite 数据库环境（含测试数据集）
- NL2SQL 数据集接入（Spider 仓库）
- Schema 获取工具：以结构化文本形式向 Agent 提供库表结构
- SQL 执行工具：接收 SQL、返回查询结果
- 执行错误捕获：解析 SQLite 报错信息（语法错误、字段不存在、类型错误等），转化为 Agent 可读的 Observation

**验收标准**：

- 给定 SQL 字符串，能返回执行结果或结构化错误信息
- 错误信息不含堆栈噪音，可直接作为模型输入
- Schema 工具能针对指定库/表生成 Agent 可理解的上下文

***

## 阶段 2：实现 Agent WorkFlow（不使用 SFT、RL）

**目标**：先跑通完整的 Agent 工作流，建立后续 RL 的行为基线。

**内容**：

- 接收自然语言问题作为输入
- 调用 Schema 工具获取数据库结构
- 基于当前 LLM 生成 SQL
- 调用 SQL Tool 执行，获得 Observation（结果或错误）
- 根据 Observation 修正 SQL，多轮迭代
- 输出最终 SQL 与执行结果
- 不要忘记，记录原始交互轨迹 Trajectory 和最终结果\*\*，\*\*供阶段3，4使用

**交付物**：一个可以完成多轮工具交互的 **NL2SQL Agent**

**验收标准**：

- 能在测试集上完成 "问题 → SQL → 执行 → 修正 → 输出" 的闭环
- 多轮交互日志完整可回放，作为阶段 3 环境设计的参照

***

## 阶段 3：构建 RL Environment

**目标**：把 Agent 工作流抽象成标准 RL 环境（gym 风格接口）。

**内容**：

- **定义 State**：
- **定义 Action**：
- **定义 Observation**：
- **定义 Episode 的开始和结束：**
- **记录 Reward**：
- **Trajectory 处理**：将 Trajectory 规范化为训练用数据格式

**交付物**：一个可以采集 RL 训练轨迹的 **环境**

**验收标准**：

- 提供 `reset() / step(action)` 标准接口
- 一条完整 trajectory 可序列化保存、可离线回放
- episode 有明确终止条件（答对 / 超过最大轮数 / 提交失败）

***

## 阶段 4：实现 SFT / RL Training

**目标**：真正训练一个 Agent 策略，而不是简单调用现成 LLM API。

**内容**：

1. **Agent SFT 数据构建**
   - 输入：
   - 操作：
   - 验证：检查工具调用、SQL 执行结果、最终答案
   - 输出：高质量 Agent SFT Dataset
2. **Agent SFT**
   - 输入：SQL SFT 后的模型（如果没有 SQL SFT，就使用 Base Model）+ Agent SFT Dataset
   - 操作：使用 LoRA 或全参数微调，学习多轮工具交互
   - 输出：Agent SFT Checkpoint
3. **Agent RL**
   - 输入：Agent SFT Checkpoint + RL Environment
   - 操作：Rollout、Reward Calculation、GRPO/PPO Update
   - 输出：RL Checkpoint
4. **Checkpoint 与训练验证**
   - 保存训练配置、模型权重、优化器状态
   - 监控训练 Reward、Execution Accuracy、工具调用次数
   - 验证模型能够正常加载并完成完整 Agent 流程
   - 输出：最终模型及训练记录

**交付物**：一个经过 RL 优化的 **NL2SQL Agent**（含保存的 Checkpoint）

**验收标准**：

- 端到端训练可复现（固定随机种子）
- Checkpoint 可加载并直接在环境中 rollout
- 训练过程中 reward 曲线呈上升趋势

***

## 阶段 5：评估与实验分析

**目标**：用数据证明 RL 是否真的改善了 Agent 的能力。

**内容**：

- 对比 RL 前后模型在测试集上的表现，核心指标：
  - **Execution Accuracy**：最终 SQL 执行结果与标准答案一致的比例
  - **SQL 修正成功率**：出错后能在后续轮次修正的比例
  - **平均工具调用次数**：反映 Agent 的效率
  - **Token 消耗**：反映推理成本
  - **Runtime：运行时间**
- 消融实验：不同 Reward 设计（纯 Execution Accuracy / 加步骤惩罚 / 加格式奖励）对训练效果的影响
- 分析与结论：RL 在哪些维度带来收益、哪些设计是关键

**交付物**：**完整实验报告**（含指标表格、训练曲线、案例分析），整理为可展示的简历项目

***

## 参考仓库

| 序号 | 用途                                     | 仓库                                                       |
| -- | -------------------------------------- | -------------------------------------------------------- |
| 1  | 技术参考（Agentic SFT + Outcome-based GRPO） | <https://github.com/Micuks/miniLLM>                      |
| 2  | 技术参考（Agentic SFT + Interactive GRPO）   | <https://github.com/Chaoqi31/text2sql-agent-rl>          |
| 3  | Agent 架构                               | <https://github.com/kartikey13kaushiq/text-to-sql-agent> |
| 4  | 测评（Spider 数据集与评测脚本）                    | <https://github.com/taoyds/spider>                       |

### 路线说明

技术参考 1 与技术参考 2 分别对应 **Agentic SFT + Outcome-based GRPO** 与 **Agentic SFT + Interactive GRPO** 两条技术路线，本项目计划对二者做效果对比，验证哪种训练范式更有效。

执行顺序上先以更简单、链路更短的 **技术参考 1** 为主打通全流程；完成之后再转型到 **技术参考 2**，补充 rollout 相关的功能与实验。
