# HelpSteer2 有序评分损失与新确认集协议

冻结日期：2026-11-17（北京时间）。本协议先于本轮确认集的任何模型推理。接续已完成的 [HelpSteer2 交叉熵试点](../reports/helpsteer2_score_pilot.md)，检验利用 0–4 评分顺序的训练目标能否改善原生 `score` 判断。原试点的官方 validation 来源 498 条 test 已被查看，本轮明确把它保留为既有的来源变化挑战集，不重新称作未见确认数据。

## 固定任务和唯一训练变化

沿用原始模型 `convaiinnovations/laya` revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`、冻结的完整短上下文数据、同一评分说明与五个有序等级。训练仍为 8,417 条、validation 1,055 条；同一 prompt 的回答属于同一划分。输入完整装入当前 512-token 配置，保持原架构与原始评分温度，不改 rubric、不重采样等级、不调学习率或训练轮数。

普通交叉熵（CE）对照直接使用首轮已完成的三轮训练与按 validation MAE 选中的第 2 轮 FP32 检查点，其来源和权重哈希写入本轮清单。新模型从相同原始 Laya 权重开始；随机种子仍为 **20261116**，各轮样本顺序相同。固定 **3 epochs、micro-batch 4、梯度累积 8、每轮 264 次更新**，AdamW、weight decay 0.01、encoder/head 学习率 `2.5e-5`/`1e-4`、cosine 调度、最低学习率 `1e-6`、梯度裁剪 1，并保存 FP32 权重。

唯一训练目标变化为 ranked probability score（RPS）形式的有序损失：对未经额外温度缩放的五个训练 logits 做 softmax，计算预测累积概率与公布整数 one-hot 目标的累积概率；对 **前四个切分点**的平方差取平均，再对 batch 取平均。最后一个累积概率恒为 1，不计入损失。没有 CE 混合系数或新的可调超参数。该目标利用等级距离，不把整数共识标签当成逐标注员不确定性分布，也不保证必然降低 MAE。

新模型仍仅按 validation 的期望分数 MAE 选检查点，平分时保留较早轮次。正式评测均重新加载所选 FP32 检查点；保存用于选择的逐题 validation 预测，核对序列化前后结果。测试/确认集不用于梯度、轮次选择或损失公式调整。

## 从保留校准池冻结确认集

原 1,051 条 calibration、646 个 prompt 组此前未参与梯度、模型选择、温度拟合或模型预测。本轮先审计首轮 `artifacts/helpsteer2/base/` 和 `artifacts/helpsteer2/sft/` 中的已有预测文件，核对没有任何原 calibration 案例；该检查只证明本工作区已记录的预测未覆盖它们，不能排除原始模型预训练暴露。

保留原数据文件、原 manifest 和原实验协议不变。将原 calibration 的排序后 prompt 组 ID 用固定种子 **20261117** 打乱，前 **323 组**组成本轮 **confirmation**，其余 **323 组**组成 **retained_calibration**，保留给未来校准。划分不使用标签、原始/CE/RPS 预测或误差。所有回答随 prompt 组一起移动；保存原始 `split="calibration"`，新增 `study_split` 标注本轮角色，逐行源字段必须与原冻结数据相同。

这是在模型评测前明确重新分配**一半**原校准池的用途，并非新增独立数据。confirmation 与训练、validation、既有 challenge 和保留校准 prompt 组均不重叠。剩余 retained_calibration 在本轮不做任何模型预测或温度拟合。

确认集来自官方 **train** 来源，和训练/内部 validation 共享数据来源；它能提供同来源、按 prompt 隔离的新留出证据，**不能代替官方 validation 来源的跨来源挑战结果**。不把在这个可能更容易的来源上的正向结果称作已解决上一轮的外部泛化差距。

## 主要终点与冻结评测顺序

主要比较为确认集上 **RPS 模型 MAE 减 CE 模型 MAE**，其中预测分数为五等级概率期望。按 prompt 组做 **5,000 次配对 bootstrap**，每次保留组内全部回答，并以回答数加权计算 MAE。只有点估计低于零且 95% percentile 区间上界低于零，才描述为本次**单种子、同来源确认集**上有可靠的改进证据；区间跨零则报告不确定。

原始 Laya 与仅由训练标签确定的中位数常数基线作为次要对照；RMSE、Spearman、Pearson、误差不超过 1 的比例、逐等级 MAE 和有序 RPS 指标作为次要诊断。共识整数的分类指标仅作辅助，不据此推断人类分歧概率质量。

评测顺序固定：先完成全部三轮 RPS 训练和 validation 选择，冻结 RPS、既有 CE、原始模型的权重/配置及预测计划，再运行 confirmation 与已查看的 498 条 challenge。保留不论正负的结果；不根据任一确认/挑战结果追加轮次、改变目标、挑选子集或切换主指标。challenge 的表现单列，且明确已被查看。确认集一旦打开也不再作为后续反复调参的“未见”证据。

数据来源、旧协议和数据哈希、普通模型锚点、新协议哈希、新角色列表、逐题 ID 与 prompt 组保存在 `reports/helpsteer2_ordinal_manifest.json`。协议对应准备脚本为 `scripts/prepare_helpsteer2_ordinal.py`。
