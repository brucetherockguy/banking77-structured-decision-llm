# BANKING77 项目启动包

建议先读《项目计划.md》。独立的 HTML 版本有可编辑成本测算，离线打开即可。输入实际按需单价和测速值后，表格会重新估算。未开通或租用任何实例。

- `run_matrix.csv` 列出推荐的 27 次训练和额外可选的 18 次交叉重复。按 tier 筛选，列中空值留给真实运行时填写。B 为未微调模型，每种启用的规模还要各评估一次 B，不计为训练。启动前按实际选择填写硬件与版本。
- `README_pilot.md` 说明如何重做分词、分层划分、五折预测和 10 份类别编号映射。已有输出在 `prepared` 和 `pilot.json` 中。复现完前三个脚本后，在本目录运行 `python check_transfer.py --data-dir pilot_data --out-dir rebuilt` 可独立核对验证集结果，输出 `rebuilt/dev_check.json`。该脚本读取随附的 `pilot.json` 确定标签顺序。
- `decision/reference_decision.py` 可直接运行自检。它仅用于核对两种读出的概率、正确路径损失、固定温度变换与 ECE 计算，模型训练需另行实现。参见 `decision/README.md`。
- 选择 5 次起步方案时只取 1.7B 第一对种子 101/17 的 S、L、R、C、D，改在 ModelArts 跑。选择加量方案时把 tier=extra 的记录也加入，两平台合计 45 次训练。固定的官方测试集只在所有方法和检查点冻结后用于统一评估。
- CSV 与 JSON 里的类名是对齐键。两位编号保留前导零，按原始 L 顺序遍历所有类别并查找每套映射，不要直接按其他映射在 JSON 中的存储顺序生成提示。

包内无模型权重、原始训练文本或测试样本。按《项目计划.md》区分已完成的 CPU 预实验、未来需要验证的假设和算力情景。来源与许可见 `README_pilot.md`。
