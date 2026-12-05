# MiniNL2SQL

基于强化学习的 NL2SQL Agent：从零搭建 SQL 执行环境、实现多轮工具交互 Agent，并通过 RL（GRPO/PPO）优化其能力，最终以完整实验报告验证 RL 的真实收益。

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

---

## 阶段 1：搭建 SQL 执行环境

**目标**：为 Agent 提供一个安全、可靠、可编程调用的 SQL 执行底座。

**内容**：
- SQLite 数据库环境（含测试数据集）
- NL2SQL 数据集接入（如 Spider / BIRD）
- Schema 获取工具：以结构化文本形式向 Agent 提供库表结构
- SQL 执行工具：接收 SQL、返回查询结果
- 执行错误捕获：解析 SQLite 报错信息（语法错误、字段不存在、类型错误等），转化为 Agent 可读的 Observation

**交付物**：一个可以被 Python 程序调用的 **SQL Tool**

**验收标准**：
- 给定 SQL 字符串，能返回执行结果或结构化错误信息
- Schema 工具能针对指定库/表生成 Agent 可理解的上下文
- 错误信息不含堆栈噪音，可直接作为模型输入

---

## 阶段 2：实现基础 Agent（不使用 RL）

**目标**：先跑通完整的 Agent 工作流，建立后续 RL 的行为基线。

**内容**：
- 接收自然语言问题作为输入
- 调用 Schema 工具获取数据库结构
- 基于当前 LLM 生成 SQL
- 调用 SQL Tool 执行，获得 Observation（结果或错误）
- 根据 Observation 修正 SQL，多轮迭代
- 输出最终 SQL 与执行结果

**交付物**：一个可以完成多轮工具交互的 **NL2SQL Agent**

**验收标准**：
- 能在测试集上完成 "问题 → SQL → 执行 → 修正 → 输出" 的闭环
- 多轮交互日志完整可回放，作为阶段 3 环境设计的参照

---

## 阶段 3：构建 RL Environment

**目标**：把 Agent 工作流抽象成标准 RL 环境（gym 风格接口）。

**内容**：
- **State**：自然语言问题、已获取的 Schema、历史 (Action, Observation) 序列
- **Action**：调用工具（获取 Schema / 执行 SQL）或提交最终答案
- **Observation**：工具返回的执行结果或错误信息
- **Reward**：以 Execution Accuracy 为核心信号，可叠加步骤惩罚（每多一次工具调用扣分）、格式奖励等
- **Trajectory 记录**：完整保存 (state, action, observation, reward) 序列与最终结果，落盘为训练用数据格式

**交付物**：一个可以采集 RL 训练轨迹的 **环境**

**验收标准**：
- 提供 `reset() / step(action)` 标准接口
- 一条完整 trajectory 可序列化保存、可离线回放
- episode 有明确终止条件（答对 / 超过最大轮数 / 提交失败）

---

## 阶段 4：实现 RL Training

**目标**：真正训练一个 Agent 策略，而不是简单调用现成 LLM API。

**内容**：
- 建立基础策略模型：SFT 冷启动（用阶段 2 的成功轨迹微调）或直接使用基础模型
- 实现 Rollout：在阶段 3 环境中批量采样 trajectory
- 实现 Reward 计算：执行正确性 + 步骤/格式惩罚
- 实现训练算法：GRPO 或 PPO（组内相对优势 / clip 机制）
- 训练循环与 Checkpoint 保存、恢复

**交付物**：一个经过 RL 优化的 **NL2SQL Agent**（含保存的 Checkpoint）

**验收标准**：
- 端到端训练可复现（固定随机种子）
- Checkpoint 可加载并直接在环境中 rollout
- 训练过程中 reward 曲线呈上升趋势

---

## 阶段 5：评估与实验分析

**目标**：用数据证明 RL 是否真的改善了 Agent 的能力。

**内容**：
- 对比 RL 前后模型在测试集上的表现，核心指标：
  - **Execution Accuracy**：最终 SQL 执行结果与标准答案一致的比例
  - **SQL 修正成功率**：出错后能在后续轮次修正的比例
  - **平均工具调用次数**：反映 Agent 的效率
  - **Token 消耗**：反映推理成本
- 消融实验：不同 Reward 设计（纯 Execution Accuracy / 加步骤惩罚 / 加格式奖励）对训练效果的影响
- 分析与结论：RL 在哪些维度带来收益、哪些设计是关键

**交付物**：**完整实验报告**（含指标表格、训练曲线、案例分析），整理为可展示的简历项目
