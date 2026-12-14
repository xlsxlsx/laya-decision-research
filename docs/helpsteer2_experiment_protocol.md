# HelpSteer2 人工回答质量评分实验协议

冻结日期：2026-11-16（北京时间），先于本任务任何 Laya 模型测试推理。依据原 proposal 的“高质量决策数据 → SFT → 困难样本 → 校准”主线，本轮转向**回答质量的五级有序评分**，以补充此前主要为意图选择的实验。首轮只检验原始 Laya 与领域 SFT，不引入检索器、候选召回或拒答阈值。

## 数据来源与目标

使用 NVIDIA 官方 [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2)，固定 revision `990b2711a36180dd19d9c94b8627844866f8982a`，许可 CC BY 4.0。只使用主数据的 `train.jsonl.gz` 和 `validation.jsonl.gz`，原始分别为 20,324 与 1,038 条 prompt-response；保留原始数据卡和文件哈希。每条包含五个人工评分属性，本轮主目标为 **helpfulness：回答对用户请求的整体帮助程度**。correctness、coherence、complexity、verbosity 仅保存在审计数据中，不作为本轮额外训练任务。

主文件的五个属性均为 0–4 的整数。官方说明最终值由相近标注者分数取均值并四舍五入得到；这里将该整数作为有序目标，不将它称为逐标注员完整概率分布。训练使用该整数的一位有效 one-hot 目标，不对主数据虚构小数或软标签。

## 评分输入与完整上下文

`state` 使用完整字符串 `User prompt:\n{prompt}\n\nAssistant response:\n{response}`，不加入任何目标值。问题类型为 Laya `score`，instructions 固定为：

> Rate the overall helpfulness of the assistant response to the user prompt. Consider whether it meets the request.

五个按 0→4 顺序排列的 criteria 是 `Not helpful at all`、`Slightly helpful`、`Moderately helpful`、`Mostly helpful`、`Fully helpful`。官方数据卡给出属性含义及 0–4 的评分尺度；这些简短等级描述是本实验的固定操作化表述，不声称逐字复用了未提供的完整标注员指南。

原始英文 Laya 固定 revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`，继续使用已部署配置的 `max_len=512` 与 `head_max_len=192`。按真实 tokenizer 和 `build_sequence` 构建空 state 前缀，前缀共 65 tokens、5 个评分 marker，留下 **447 state tokens**。每条候选记录先完整分词，只有全部 prompt 与 response 能装入剩余空间、且原内容不含会被替换的 mask token 时才纳入；最终序列还必须与传入完整 state token IDs 的构建结果一致。**不截断后继续训练或评测**。

按行做长度资格筛选：一对回答中较短的一条可保留，较长的一条可排除；因此本轮是单回答评分，不做成对偏好结论。同一规范化 prompt 的所有保留回答仍必须属于同一数据划分。报告原始与保留比例、长度和分数分布，并把结论明确限定为**能完整装入当前 512-token 配置的短上下文子集**。

## 冻结划分与数据审计

官方 validation 的合格行作为新的最终 **test**，不用于梯度、选检查点或校准。去重键为大小写折叠并合并空白的 prompt；凡官方 train prompt 与官方 validation 重叠，先剔除整个低优先级 train prompt 组。规范化 prompt-response 完全重复的行只保留一条；若同一对文本出现冲突 helpfulness，则排除该文本对并记录，而不任意挑标签。

剩余合格的官方 train 按规范化 prompt 分组，组 ID 是 SHA-256。将排序后的组 ID 用种子 **20261116** 打乱，按组数 **80% / 10% / 剩余** 分为 train、validation、calibration。所有来源行 ID、prompt 组 ID、剔除日志、完整文本分词长度、目标分布与 SHA-256 保存到冻结清单。独立 calibration 不参与首轮训练或检查点选择。

## 原始基线、训练及评价

从固定**原始 Laya**重新训练，不从银行或 CLINC150 权重继续训练。首轮固定 **3 epochs**，micro-batch 4、梯度累积 8、AdamW、weight decay 0.01，encoder/head 学习率 `2.5e-5` / `1e-4`，cosine 调度、最低学习率 `1e-6`、梯度裁剪 1、种子 20261116。以 one-hot 交叉熵训练现有 score 输出，不改变原架构。检查点保存完整 FP32 权重，避免此前 FP16 存储造成的附加舍入差异。

主要终点是 test 上**预测期望分数** `Σ_i i p_i` 与人工 helpfulness 整数的 **MAE**，越低越好；按 validation MAE 最小选择检查点。原始与 SFT 在相同冻结 test 上逐题配对，另给使用梯度训练 helpfulness 中位数的常数基线。RMSE、Spearman、Pearson、误差≤1 比例为次要指标；五级 argmax accuracy/macro-F1/ECE 如报告仅作辅助，不能替代有序评分误差或被解释为人类偏好概率可靠性。

主要差异为 SFT MAE 减原始 Laya MAE，按 **prompt 组**配对 bootstrap 估计 95% 区间，确保同一 prompt 的两个回答一同重采样。报告不论正负；若 SFT 未改善或低于常数基线，先分析训练池错误和任务转换问题，不能根据 test 改写 rubric 或调参。当前单种子是新任务试点；若后续做训练池困难样本二阶段训练，将另冻结同预算普通续训对照，测试错误不回流梯度训练。
