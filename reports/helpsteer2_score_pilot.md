# HelpSteer2 交叉熵基线

本页保留[有序评分方案](../docs/helpsteer2_ordinal_protocol.md)引用的基线方法与运行步骤。模型根据用户请求和回答预测 helpfulness 的五级概率分布，按期望分数的验证集平均绝对误差选择检查点。后续有序评分实验保留已查看的测试集作为挑战集，并从原校准集划出独立确认集。

按[原始实验方案](../docs/helpsteer2_experiment_protocol.md)取得指定版本的 `README.md`、`train.jsonl.gz` 和 `validation.jsonl.gz`，放入 `data/source/helpsteer2/`。准备好 CUDA 和脚本指定版本的 Laya 本地缓存后，在仓库根目录运行以下命令。

```sh
python scripts/prepare_helpsteer2.py
python scripts/evaluate_helpsteer2.py --model base
python scripts/train_helpsteer2.py
python scripts/evaluate_helpsteer2.py --model sft
python scripts/compare_helpsteer2.py
```

后续步骤见 [run_helpsteer2_ordinal_study.py](../scripts/run_helpsteer2_ordinal_study.py)。请保留本轮生成的清单、预测和选定检查点，供后续校验使用。
