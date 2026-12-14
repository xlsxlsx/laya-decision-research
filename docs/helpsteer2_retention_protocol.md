# HelpSteer2 微调后的原生任务能力保持诊断

协议固定日期：2026-11-18（北京时间），先于本次 CE/RPS 检查点在该诊断上的推理。它是当前评分损失实验的**次要诊断**，不改变 [有序损失主要协议](helpsteer2_ordinal_protocol.md)、确认集划分、主要终点或已完成的模型选择。

## 问题与固定模型

本诊断检查：单独学习人工帮助性 `score` 后，原始 Laya 的 `choice`、`score`、`noul` 行为是否保持。模型固定为有序评分实验计划中的原始 Laya、已完成的 HelpSteer2 CE 检查点，以及验证集选定的 RPS 检查点。运行前必须通过 `evaluate_helpsteer2_ordinal.require_completed_models()`，将三个权重/配置和普通/有序训练摘要固定到同一模型计划。

不基于本诊断选择轮次、改变损失、拟合温度、更新权重或替换主实验模型。本次没有额外训练或校准。

## 既有基准与来源核验

使用先前已评测的 `LocalLLaMA/typed-decisions`，config `all`、split `test`、固定 revision `c76749ec58bd8c3d2ea706b31c333a9059c38f90`。共 **400 个完整案例、2,000 个决策**，四个 workflow 各 100 例；包含 600 个 `choice`、600 个 `noul`、800 个 `score`。

只读加载该固定版本的本机 Arrow 缓存，按原基线脚本的源行规范化方式重新计算 SHA-256，必须等于原报告的 `12f5aa20c4966473a579ef143619272c6cd86bbefaf334c072921dbc34e2151d`。每个案例的 ID、workflow、完整 state、questions 与 gold 都必须和原基线逐题缓存完全一致；不删题、改题或选择易例。

原始模型直接复用通过上述配对与指标重算核验的 `artifacts/base_laya_typed_decisions_predictions.jsonl`。其报告中的模型仓库、固定 revision、数据 revision 和校验和必须与本次模型计划和固定基准一致；报告中的整体与分类型指标必须能从缓存复算。缓存、原报告和原始源 Arrow 文件的当前 SHA-256 写入诊断身份元数据。若数据或基线身份不符，则停止而不自动替换既有基线。

CE 和 RPS 的输入从固定源行的 JSON 字符串解析，保留原始输入顺序；不从经过排序保存的基线 state 重新拼接输入。继续使用原始 `agent.predict(state, questions)` API 流程及现有温度/长度配置；这与既有 typed-decisions 基线的处理口径相同。按模型、配置、数据和主实验计划哈希验证后允许恢复未完成的逐案例前缀。保留每例五题一起评测。

## 指标与解释

复用 `evaluate_typed_decisions.score` 的既有指标口径：总体以及 `choice`、`score`、`noul` 各自的**教师硬标签一致率**、soft Brier、hard Brier、NLL；单独报告 `score` 的期望分数相对教师期望分数的 MAE、误差不超过 1 的比例。总体一致率按 2,000 个决策加权，分类型分母独立列出。

HelpSteer2 的人工整数帮助性标签与本基准的合成教师决策标签含义不同；本报告不合并两者为单一“正确率”，也不把教师一致率解释为真实业务正确率。本基准此前已被查看，并非新的独立确认数据。它支持能力保持与遗忘现象的描述，不代替新任务上的泛化结论。

报告 CE、RPS 相对原始模型，以及 RPS 相对 CE 的整体/分类型一致率变化与评分 MAE 变化，保留改善和退步。该诊断不设置推广门槛，不作为主实验成功与否的替代指标。历史和当前运行的延迟仅随逐题记录保存，不用于声称模型固有加速。

## 产物与执行

脚本：`scripts/evaluate_helpsteer2_retention.py`。模型计划完成后执行：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_helpsteer2_retention.py
```

无需 GPU 的源数据与历史基线检查可先执行 `--audit-only`。最终报告为 `reports/helpsteer2_retention.json`；新的 CE/RPS 逐案例预测与固定身份元数据保存在 `artifacts/helpsteer2/retention/`。原基线与主实验文件保持不变。
