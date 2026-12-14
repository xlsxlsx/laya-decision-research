# Laya Decision Research

Tools for training and evaluating typed decisions with [Laya](https://github.com/NandhaKishorM/laya). The project studies intent routing, ordinal scoring, binary decisions and probability calibration.

本项目研究三类决策任务。意图路由从候选项中选择答案，回答质量评分估计 0–4 分的概率分布，二元判断预测评论是否中性。实验脚本覆盖数据划分、监督微调、难例构造、温度校准、候选顺序扰动和拒答评估。

## 快速开始

仓库不含数据集。核心命令行工具支持 Python 3.10 及以上版本。在仓库根目录执行以下命令即可运行测试，并在本地生成一个纯数字示例，无需显卡或模型权重。

```sh
python -m pip install -e .
python -m unittest discover -s tests -p test_pipeline.py
python scripts/create_sample.py
python -m laya_research validate data/sample.jsonl
```

验证结果应包含 `records = 12` 和 `sources = 4`。每个数字对应一条 `choice`、一条 `score` 和一条 `noul` 记录。这三条记录共享 `source_id`，必须属于同一个分区。生成脚本会保留同名已有文件。Git 忽略整个 `data/` 目录。

## 实验环境

实验环境使用 Python 3.12 和 Git。建议在独立虚拟环境中安装。需要 GPU 时，先安装与本机匹配的 PyTorch 构建。[实验依赖](requirements-research.txt)列出原环境的直接依赖，并固定了上游 Laya 的 Git 提交。

```sh
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
```

在仅有源码和实验依赖的环境中，55 项测试可以运行，6 项数据审计会跳过。准备好 BANKING77 四个种子的清单和数据、CLINC150 划分清单、HelpSteer2 有序评分清单及其关联文件后，对应审计会自动运行。

### 在 CPU 上测试推理

首次执行需要访问模型仓库。也可以将 `--model` 替换为本地检查点路径。

```sh
python -m laya_research predict data/sample.jsonl --split test --model convaiinnovations/laya --device cpu --output artifacts/sample.jsonl
python -m laya_research report artifacts/sample.jsonl --output artifacts/sample_metrics.json
```

查看 `python -m laya_research --help` 可获取全部命令。`mine-hard` 只使用训练集，`fit-calibration` 只使用校准集。`compare` 会核对两次预测的样本 ID、标签及选项。

## 实验入口

| 研究问题 | 入口与说明 |
| --- | --- |
| 候选检索是否遗漏正确意图 | [BANKING77 检索](scripts/retrieve_banking77_candidates.py) · [CLINC150 实验方案](docs/clinc150_experiment_protocol.md) |
| 有序损失能否改善回答评分 | [HelpSteer2 基线](reports/helpsteer2_score_pilot.md) · [有序评分方案](docs/helpsteer2_ordinal_protocol.md) |
| 人工标注有分歧时如何训练 | [GoEmotions 投票监督](docs/goemotions_vote_supervision_protocol.md) |
| 相同预算下，单任务和多任务表现如何 | [训练设计](docs/multitask_decision_protocol.md) · [多任务训练](scripts/run_multitask_decisions.py) |
| 增加不同样本与重复训练的区别 | [规模对照](scripts/run_decision_data_scale.py) · [50K 评测](docs/scale50_evaluation_protocol.md) |
| 拒答后还能覆盖多少请求 | [拒答评估](docs/rejection_coverage_protocol.md) · [风险曲线复核](paper_20261213/reproduce/verify_risk.py) |

### 在本地准备意图数据

以下命令从各自的上游仓库获取数据，并使用脚本中记录的版本。运行前请查阅对应项目的数据使用条件。

```sh
git clone https://github.com/PolyAI-LDN/task-specific-datasets.git data/source/banking77-upstream
git -C data/source/banking77-upstream checkout --detach 57ec275d8078af65b7731c2a98be812d844a6d6b
python scripts/prepare_banking77.py

git clone https://github.com/clinc/oos-eval.git data/source/clinc150-upstream
git -C data/source/clinc150-upstream checkout --detach 828f8093932c8fe6ca7936c3d2e52903b1c523de
python scripts/prepare_clinc150.py
```

## 复现范围

- [核心代码](src/laya_research)和[实验脚本](scripts)随仓库提供。[实验方案](docs)参与部分脚本的 SHA-256 校验，请保留原始内容和换行格式。
- 原始数据集、预处理语料、模型权重和逐条预测需要单独获取或生成。部分脚本要求 CUDA 和已缓存的 [Laya 检查点](https://huggingface.co/convaiinnovations/laya/tree/55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851)。[阈值配置](reports/rejection_coverage/policy.json)用于银行场景测试。
- [统计分析代码](paper_20261213/reproduce)依赖历史实验输出。`analyze.py` 读取语料、清单、报告和预测，生成统计表。`verify_risk.py` 使用生成的三个风险 CSV 文件复核结果。`charts.py` 还需要 pandas 和 Matplotlib。
- 用于构建离线交付包、核对历史报告及复查已训练模型的脚本依赖原实验工作区。仅凭此仓库无法重放全部历史结果。
