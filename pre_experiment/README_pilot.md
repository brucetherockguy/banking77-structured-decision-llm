# BANKING77 编号设计预实验

只需 CPU。程序下载三份 Qwen3 分词器、BANKING77 训练集、标签和数据卡。无需模型权重或云账号，不读取测试样本。现有输出可以直接查看。要重现结果，在脚本所在目录运行下列命令。

```bash
python -m pip install tokenizers==0.23.3 Jinja2==3.1.6 PyYAML==6.0.4
python pilot.py --data-dir pilot_data > pilot_rebuilt.json
python prepare_codes.py --data-dir pilot_data --pilot-json pilot_rebuilt.json --out-dir rebuilt
python verify_codes.py --data-dir pilot_data --out-dir rebuilt
```

已用 Python 3.13.9 运行。首次运行需要能访问 Hugging Face 和 GitHub 原始文件。下载件按 SHA-256 校验，再次运行可复用。后两个脚本只用 Python 标准库。若已备好原始训练集和随附的 `pilot.json`，可以直接运行后两条命令，将第二条脚本的 `--pilot-json` 参数替换成 `pilot.json`。保留断言检查，运行时不要加 `-O`。

## 怎样使用文件

- `pilot.json` 保存每套完整提示模板、输入长度、含答案及结束符的序列长度和 77 个备选单 token 编号。均值按全部 10,003 条原始训练样本计算，未含批内填充。分词器与模板在 Qwen3-0.6B、1.7B 和 4B 上的文件哈希相同。
- `prepared/split.csv` 的 row_id 是原始 train.csv 排除表头、从零开始的 CSV 记录号。先按这个文件划分样本，再做任何模型训练。标签按 Hugging Face ClassLabel 顺序编号。原始 GitHub categories.json 的顺序不同，跨来源对齐请使用标签名称。
- `prepared/codebooks.json` 的第一层键为实验方案，第二层键为原始类别名称，值为两位字符串编号。加载时保留前导零。构造提示时，将列表中每个类别前的编号替换成该类别的新编号，答案同步替换。计分前从编号反查类别名称。若研究编号分组效应，主比较应固定列表展示顺序，另设独立的列表重排实验，防止两者混淆。
- `prepared/oof_predictions.csv` 记录折外预测。`prepared/confusions.csv` 按无向错分次数从高到低列出所有非零边和两个方向的计数。`prepared/swap_traces.json` 记录每轮目标值。`prepared/summary.json` 汇总指标。单独运行 `verify_codes.py` 会从导出的折外预测复算每套映射的目标值，并对最终方案尝试全部两两交换，检查是否仍可改进。

## 设计与读数

种子 42。对文本 casefold 后压缩连续空白，4 组重复文本全部留在训练部分且同组同折。每类从其余互异样本中各留 10 条供调参、10 条供校准，得到训练 8,463 条、验证 770 条、校准 770 条。

仅在 8,463 条训练数据上做分层五折。每折用另外四折建立词 unigram 和 bigram 词表，词频取原始计数，IDF 取 1 + ln((1 + 样本数) / (1 + 文档频率))。文档按 L2 归一化，类别中心取该类别训练向量的平均值后再归一化。按余弦相似度最大值预测，平局取较小类别 ID。每条样本恰好预测一次。

折外准确率 78.32%，1,835 次错分形成 547 条非零无向边。无向边权为两个方向的错分数之和。目标值为十位数字相同的类别对之间的边权总和。分组容量固定为七组各 10 类、末组 7 类。L 沿用 HF 标签顺序。R 使用 17、29、43 三个独立种子打乱。C 和 D 从各自配对的 R 出发，每轮选择目标增加或降低最多的一次交换，平局取编号字典序最早的一对，直到不能改善。只能保证两两交换下的局部最优。

| 方案 | 种子 17 | 种子 29 | 种子 43 | 同十位错分占全部错分的平均比例 |
|---|---:|---:|---:|---:|
| R 随机 | 128 | 190 | 263 | 10.55% |
| C 集中 | 1,091 | 1,023 | 1,042 | 57.33% |
| D 分散 | 3 | 2 | 11 | 0.29% |

L 的同十位错分数为 315，占 17.17%。方案优化和上述比例使用同一张训练集混淆图，比例只描述编号分组差异。所有方案的 TF-IDF 预测完全相同。哪套编号能改善大模型的判断、置信度或推理延迟，仍需在独立数据上实验。

## 来源

[PolyAI 银行意图识别数据](https://github.com/PolyAI-LDN/task-specific-datasets) 由 Casanueva 等发布，使用时请保留作者及 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可说明。此处从原始数据派生了划分、折外预测、混淆统计和类别编码。[数据卡](https://huggingface.co/datasets/PolyAI/banking77/blob/main/README.md) 给出 HF 类别索引。分词器来自 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main) 、[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/main) 和 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/main)。
