"""BANKING77 两位编号的纯 Python 数值参考。仅核对概率和指标，不支持反向传播。

输入均为未截断的全词表 logits，答案范围为 00 到 76，每个答案只含两位数字。
不计入括号、空格、换行或 EOS。编号顺序由调用方与类别表对齐。
"""

import math
import unittest


def _log_softmax(values):
    """先减最大值再归一化，避免大 logits 造成溢出。"""
    peak = max(values)
    shifted = [v - peak for v in values]
    log_z = math.log(math.fsum(math.exp(v) for v in shifted))
    return [v - log_z for v in shifted]


def score77(root, prefixes, digit_ids):
    """返回 (tree_logp, raw2_logp)，两个长度为 77 的自然对数概率列表。

    root[v] 是回答第一位前的 logit。prefixes[d][v] 是已输入十位 d 后的
    logit，d 为 0..7。digit_ids[i] 表示字符 i 在真实上下文中的 token ID。
    """
    vocab = len(root)
    if len(prefixes) != 8 or any(len(row) != vocab for row in prefixes):
        raise ValueError("需要 8 行前缀 logits，每行与 root 的词表长度相同")
    if (len(digit_ids) != 10 or len(set(digit_ids)) != 10
            or any(type(i) is not int or not 0 <= i < vocab for i in digit_ids)):
        raise ValueError("需要按数字 0..9 顺序提供 10 个不同且有效的 token ID")
    if any(not math.isfinite(v) for row in (root, *prefixes) for v in row):
        raise ValueError("请输入未经屏蔽的有限 logits")

    # Tree 只对合法分支归一化。Raw2 先在完整词表归一化，末尾再对叶子归一化。
    tree_root = _log_softmax([root[i] for i in digit_ids[:8]])
    raw_root = _log_softmax(root)
    tree_logp, raw_joint = [], []
    for d, row in enumerate(prefixes):
        legal = digit_ids[:7] if d == 7 else digit_ids
        tree_child = _log_softmax([row[i] for i in legal])
        raw_child = _log_softmax(row)
        for u, token_id in enumerate(legal):
            tree_logp.append(tree_root[d] + tree_child[u])
            raw_joint.append(raw_root[digit_ids[d]] + raw_child[token_id])
    return tree_logp, _log_softmax(raw_joint)


def correct_last_branch(tree_logp):
    """十位 logit 加 log(分支大小)，等价于各叶的概率乘以该组大小后统一归一化。"""
    if len(tree_logp) != 77 or not all(math.isfinite(z) for z in tree_logp):
        raise ValueError("需要 77 个有效的树形对数概率")
    return _log_softmax([z + math.log(7 if i >= 70 else 10) for i, z in enumerate(tree_logp)])


def gold_nll(logp, gold):
    """金标编号为整数 0..76。Tree 的负对数叶概率即两步合法分支交叉熵之和。"""
    if len(logp) != 77 or type(gold) is not int or not 0 <= gold < 77:
        raise ValueError("需要 77 个对数概率和 0..76 的整数金标")
    return -logp[gold]


def probabilities(logp, temperature=1.0):
    """在最终 77 个候选上做一次温度缩放，返回普通概率。T 在校准集上另行拟合。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须为有限正数")
    if len(logp) != 77 or not all(math.isfinite(x) for x in logp):
        raise ValueError("需要 77 个有限的对数概率")
    peak = max(logp)
    scaled = [(x - peak) / temperature for x in logp]
    return [math.exp(v) for v in _log_softmax(scaled)]


def ece15(rows, labels):
    """15 个等宽箱的 top-label ECE，范围 0..1。置信度 1 计入最后一箱。"""
    if not len(rows) or len(rows) != len(labels):
        raise ValueError("预测与金标必须非空且数量相同")
    bins = [[] for _ in range(15)]
    for p, y in zip(rows, labels):
        if (len(p) != 77 or not all(0 <= v <= 1 for v in p)
                or not math.isclose(math.fsum(p), 1, abs_tol=1e-6)):
            raise ValueError("每行应为 77 类的普通概率且和为 1")
        if type(y) is not int or not 0 <= y < 77:
            raise ValueError("金标应为 0..76 的整数")
        pred = max(range(77), key=p.__getitem__)
        conf = p[pred]
        bins[min(int(15 * conf), 14)].append(float(pred == y) - conf)
    # 每箱的 |正确数 - 置信度之和| 等于箱内样本数乘以校准误差。
    return math.fsum(abs(math.fsum(b)) for b in bins) / len(rows)


class SelfCheck(unittest.TestCase):
    def setUp(self):
        self.ids = [4, 7, 2, 1, 10, 6, 9, 0, 3, 8]  # ID 5、11 为非法 token
        self.root = [0.0] * 12
        self.children = [[0.0] * 12 for _ in range(8)]

    def scores(self):
        return score77(self.root, self.children, self.ids)

    def test_uniform_logits_and_last_branch(self):
        tree, raw = self.scores()
        for logp in (tree, raw):
            self.assertEqual(len(logp), 77)
            self.assertAlmostEqual(math.fsum(map(math.exp, logp)), 1)
        for k in range(77):
            self.assertAlmostEqual(math.exp(tree[k]), 1 / (56 if k >= 70 else 80))
            self.assertAlmostEqual(math.exp(raw[k]), 1 / 77)
        self.assertAlmostEqual(gold_nll(tree, 76), math.log(8) + math.log(7))
        self.assertNotAlmostEqual(tree[76], raw[76])

    def test_branch_size_correction(self):
        tree, raw = self.scores()
        fixed = correct_last_branch(tree)
        for lp in fixed:
            self.assertAlmostEqual(math.exp(lp), 1 / 77)
        self.children[7][self.ids[1]] = 4
        changed, _ = self.scores()
        corrected = correct_last_branch(changed)
        self.assertAlmostEqual(corrected[71] - corrected[70], changed[71] - changed[70])

    def test_illegal_digit_after_seven(self):
        before, raw = self.scores()
        self.children[7][self.ids[7]] = 50  # 77 非法
        after, raw_changed = self.scores()
        self.assertEqual(before, after)
        self.assertLess(raw_changed[76], raw[76])

    def test_illegal_word_and_global_normalization(self):
        before, raw = self.scores()
        self.children[2][11] = math.log(13)  # 该前缀的全词表分母从 12 变为 24
        after, changed = self.scores()
        self.assertEqual(before, after)
        self.assertAlmostEqual(math.exp(changed[20] - changed[10]), 0.5)
        self.assertNotAlmostEqual(raw[20], changed[20])

    def test_temperature_preserves_unique_top1(self):
        self.root[self.ids[3]] = 2
        self.children[3][self.ids[9]] = 4
        for logp in self.scores():
            for t in (0.3, 1, 2.5):
                p = probabilities(logp, t)
                self.assertAlmostEqual(math.fsum(p), 1)
                self.assertEqual(p.index(max(p)), 39)
            self.assertLess(probabilities(logp, 2.5)[39], probabilities(logp)[39])
            with self.assertRaises(ValueError):
                probabilities(logp, 0)

    def test_extreme_logits_and_no_probability_roundtrip(self):
        self.root[self.ids[1]] = 10000
        self.children[1][self.ids[2]] = -10000
        for logp in self.scores():
            self.assertTrue(all(math.isfinite(x) for x in logp))
            self.assertAlmostEqual(math.fsum(probabilities(logp)), 1)
            self.assertGreater(gold_nll(logp, 12), 9999)

    def test_ece_groups_and_endpoint(self):
        p = [0.6, 0.4] + [0.0] * 75
        certain = [1.0] + [0.0] * 76
        self.assertAlmostEqual(ece15([p, p, certain], [0, 1, 1]), (0.2 + 1) / 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
