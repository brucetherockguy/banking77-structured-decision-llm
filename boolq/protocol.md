# Qwen3-1.7B 在 BoolQ 上的零样本迁移评估

## 数据与设置

考察银行客服分类微调前后，模型在给定英文段落的情况下判断问题是否成立的能力。采用 Google 发布的 [BoolQ](https://huggingface.co/datasets/google/boolq) 官方验证集，3,270 题中有 2,033 条 Yes，1,237 条 No。多数类基线为 62.17%。出处见 Clark 等人的 [BoolQ 论文](https://arxiv.org/abs/1905.10044)。数据许可见 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。压缩包保留数据获取和转换脚本，输入段落单独存放。原始版本和哈希在 inputs/source.json。

- B 是原始模型。18 份 LoRA 均按 BANKING77 验证集上的树形 Macro-F1 选择最佳轮次。S 表示原始编号 SFT，L 表示原始编号 Tree，R/C/D 分别表示随机、集中、分散编号 Tree，SC 表示集中编号 SFT。训练种子 101/102/103 与映射种子 17/29/43 一一配对。原始编号固定。
- 未使用 BoolQ 训练集，不做温度校准、阈值调整和提示搜索。BANKING77 测试集保持封存。
- 关闭思考模式，所有模型使用同一个固定英文提示。去掉段落与问题首尾空白，若问题末尾没有问号则补上。使用全量输入，未截断。模板、软硬件信息和 LoRA 哈希在 eval_v1/manifest.json。
- 对每条样本核对了 Yes 和 No 的单 token 边界。取回答首位置的两个候选分数归一化，Yes 更高时判 Yes，相等时判 No。采用 BF16 前向，双精度计算条件概率。报告结果衡量二选一的判断能力。自由生成不在本轮评估范围内。
- 左侧填充，按长度分 80 批。各模型输入次序一致。原始编号与重新编号只指 BANKING77 的训练方案，BoolQ 读出均为相同的 Yes/No 两个词。

## 如何读结果

| 文件 | 内容 |
|---|---|
| report_v1/models.csv | 19 个模型的指标、相对原模型的得失样本数、二分类混淆矩阵、并列处理敏感性 |
| report_v1/groups.csv | 三个检查点的算术平均和准确率样本标准差，原模型只评一次 |
| report_v1/paired.csv | 左侧减右侧的准确率差，单位为百分点，附 95% 配对重采样区间 |
| report_v1/verified.json | 复核的样本量和统计汇总 |
| eval_v1/*.csv | 每个模型的逐题输出，行号从 0 开始，0 为 No，1 为 Yes。含候选分数、条件概率、全词表首选 token 和两候选的总概率质量 |
| eval_v1/*.json | 各次运行的配置和指标 |
| results18/summary.csv | 对应检查点的 BANKING77 验证集指标 |

Macro-F1 给两个类别相同权重。ECE 以获胜候选置信度划分 15 个等宽区间。配对比较先对每道题求各训练种子答对比例，再将相同段落下的题目作为一组做 2,000 次有放回抽样，使用种子 42 和百分位区间。此区间只反映固定模型下的样本不确定性，无法反映未观测训练种子的变化。多组比较具有探索性。

BF16 有分数并列，模型表列出了并列改判 Yes 和随机打破平局的敏感性。跨任务结论仅适用于本轮提示和双候选决策，不能推广至所有通用任务。分析准确率时同步检查两类召回率和 Yes 预测比例。

## 复现

在原项目副本上保留 results18/members.json、模型和 runs 目录。inputs/prepare_data.py 可在有 pyarrow 的环境重新转换数据。使用原虚拟环境，在新输出目录运行以下命令。已完成的实验无需重跑。

```bash
.venv/bin/python -B -u boolq/evaluate.py >boolq/evaluate.log 2>&1
.venv/bin/python -B boolq/verify.py final
```

已存在的逐题结果可用 `.venv/bin/python -B boolq/verify.py progress` 只读复算。members.json 记录归档中各文件的 SHA-256，归档本身的校验值保存在包外的 SHA256SUMS 中。
