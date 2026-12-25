# BANKING77 单卡训练项目

当前运行目录为 `/root/autodl-tmp/banking77`。同一块 AutoDL RTX 4090D 串行执行。程序不调用任何付费模型 API，也不包含云账号或 SSH 凭据。

## 进度和暂停

在服务器终端执行下面两条命令可查看当前队列、步数、训练吞吐和已完成的验证指标。

```bash
cd /root/autodl-tmp/banking77
.venv/bin/python status.py
```

首轮调度日志在 `logs/first.log`，单个实验日志在 `logs/<run_id>.log`，最后状态保存在 `runs/first.json`。需要在当前训练结束后暂停时，在项目目录创建空文件 `PAUSE`。下一组开始前调度器会检查它。移走这个文件后才能继续。暂停和训练结束均不会自动关闭实例，实例开机期间仍有计费。

首轮命令为 `launch.py --stage first --tag first --wait 900 --hours 4`。四小时只限制继续启动下一组，不会中断正在训练的模型，也不是强制关机定时器。不要在已有队列运行时重复启动。队列会检查本地权重的 SHA-256，串行运行以下任务。

1. `1.7B_smoke` 从训练集选 32 条不同类别的样本，做过拟合、保存和重载校验。小样本拟合率仅用于排查错误。
2. `1.7B_B_dev` 在全部 770 条开发样本上测试原模型的自由生成、树内归一化、两位全局概率及末组修正。
3. S、L、R、C、D 五组 LoRA，每组训练两轮。训练种子 101，随机、集中、分散编号来自同一映射种子 17。每轮在开发集评估，按树形 Macro-F1 保留最优适配器。正式测试不在此队列内。

## 复现

已有环境使用预装的 PyTorch 2.12.1+cu130 和独立 Python 3.12 环境。在新的 Linux CUDA 实例上，先确保基础 Python 已能用 GPU，按下面命令准备环境。原实例已有数据和模型，无需再下载。

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python fetch_model.py Qwen3-1.7B
.venv/bin/python check.py
.venv/bin/python gpu_check.py
.venv/bin/python -u launch.py --stage first --tag first --hours 4
```

仅在准备继续扩大实验时启用下列阶段。首轮完成后运行 `--stage main --tag main` 将跳过已有的成功实验并补齐 1.7B 共 18 次，`--stage all --tag cross` 会将 1.7B 扩展到 36 次。跨规模组分别用 `--size 0.6B` 与 `--size 4B` 运行 `--stage main`，需先下载相应的公开模型并检查显存。建议 4B 先用 `--micro 1 --eval-batch 2 --checkpoint`。上述组别没有随首轮一起启动。

每个任务独占一个输出目录。已成功的配置可跳过，缺少 `done.json` 的同名目录会让队列停止，防止覆盖。修复后用单独的输出路径重跑不完整的实验。调整代码、权重或主要配置后请使用与原结果不同的 `--suffix`。脚本不承诺在优化器更新中途断点续训。

## 文件和指标

- `run_matrix.csv` 列出 27 次计划训练和 18 次可选重复，实际完成情况以各目录的 `done.json` 为准。
- `data/split.csv` 的行号从 0 开始，排除表头。代码只读取官方训练 CSV，核对文件哈希、标签与重复文本分组。校准和测试不参与训练或检查点选择。
- `decision.py` 计算两位数字的全词表 SFT 和树形损失。推理共享每个请求内部的 KV 缓存，展开 8 个十位前缀并评估 77 个叶子。最后一组仅允许个位 0–6。
- `check.py` 与 `tests/reference_decision.py` 校验损失、梯度、概率、分词边界和映射。GPU 检查用随机微型模型验证两种更新和适配器重载。
- `runs/<run_id>/manifest.json` 记录模型、环境、模板与编号反查表。`dev1.json` 和 `dev2.json` 是各轮指标，同名 JSONL 是逐样本分数，按编号 00–76 排列。跨编号对照要先按 `label_by_code` 还原类别。
- `selection.json` 标记最优轮次，`best/` 保存 LoRA 而非整套模型。`adapters.restore` 用相同精度重建适配器并读取权重。评估脚本在模型推理前调用 `eval()`。

## 数据和许可

公开训练数据来自 Casanueva 等人的 [BANKING77 原始数据](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。训练 CSV 未改动，另外派生了划分、类别编号和统计。模型来自 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)，下载脚本读取 ModelScope 上 Qwen 官方仓库并核对哈希。此包不含模型权重和测试数据。

## 逐题复核

在服务器项目根目录运行 `.venv/bin/python audit.py`。脚本只读已完成的验证结果，在 CPU 上检查 770 条验证记录的编号、真实标签、77 类概率归一化和检查点选择，并独立复算准确率、Macro-F1 与非法数。已完成的 1.7B 主实验按训练种子配对，先还原到同一套类别名，再做 2,000 次配对重采样。区间只反映样本波动，不能代替多种子重复。使用 `--bootstrap 0` 可以关闭重采样。

解压本地训练包后，在包内根目录运行 `python3 audit.py --root 启动记录/runs` 可复核原模型验证结果。使用 Python 3.10 或以上即可。本地精简 CSV 中的编号是整数，0 代表 00，−1 代表非法输出。原始完整概率、生成文本和后续训练记录在服务器的 `runs/` 下。

## 可选的微调后自由生成对照

首轮完成后可在同一环境运行下面的命令。该步骤没有自动排入队列，会额外用卡。脚本检查每组最优适配器、编号表及首批验证分数，再用完整词表贪心生成。只评估 770 条验证样本，结果另存于 `dev_generation/<run_id>/`。运行时若训练仍在占用队列锁，脚本会退出。已有同名结果不会被覆盖。

```bash
.venv/bin/python dev_generation.py 1.7B_S_L_s101 1.7B_L_L_s101 1.7B_R_R17_s101 1.7B_C_C17_s101 1.7B_D_D17_s101
```

`tree_minus_generation` 中 `left_only` 和 `right_only` 分别为仅树形决策答对和仅自由生成答对的条数。`recovered_invalid` 是自由生成格式非法、树形决策答对的条数。生成速度仅作为批量吞吐记录，不能用作单请求延迟。
