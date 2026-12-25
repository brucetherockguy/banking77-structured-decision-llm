"""Independently check splits, OOF counts, exported graph, codebooks and local optima.
python verify_codes.py --data-dir pilot_data --out-dir prepared
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from itertools import combinations
from pathlib import Path
import random


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(data, out):
    raw = read_csv(data / "train.csv")
    split = read_csv(out / "split.csv")
    result = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    books = json.loads((out / "codebooks.json").read_text(encoding="utf-8"))
    pred = read_csv(out / "oof_predictions.csv")
    classes = [k for k, v in sorted(books["L"].items(), key=lambda kv: kv[1])]
    assert len(raw) == len(split) == 10003
    groups = defaultdict(list)
    for idx, (r, s) in enumerate(zip(raw, split)):
        assert int(s["row_id"]) == idx and r["category"] == s["label"] == classes[int(s["label_id"])]
        groups[" ".join(r["text"].casefold().split())].append((s["split"],s["oof_fold"]))
    assert all(len(set(g)) == 1 for g in groups.values())
    assert sum(len(g) > 1 for g in groups.values()) == result["duplicate_groups_in_train"]
    assert all(g[0][0] == "train" for g in groups.values() if len(g)>1)
    for part in ("dev", "calib"):
        assert Counter(r["label"] for r in split if r["split"] == part) == {k:10 for k in classes}
    train = {int(s["row_id"]) for s in split if s["split"] == "train"}
    assert len(pred) == len(train) == 8463 and train == {int(r["row_id"]) for r in pred}
    for r in pred:
        s = split[int(r["row_id"])]
        assert r["oof_fold"] == s["oof_fold"] and 0 <= int(r["oof_fold"]) < 5
        assert r["true_id"] == s["label_id"] and 0 <= int(r["pred_id"]) < 77
    errors = Counter((classes[int(r["true_id"])], classes[int(r["pred_id"])])
                     for r in pred if r["true_id"] != r["pred_id"])
    assert sum(errors.values()) == result["oof_errors"]
    assert 1 - sum(errors.values()) / len(pred) == result["oof_accuracy"]
    edges = read_csv(out / "confusions.csv")
    assert len(edges) == len({(e["label_a"], e["label_b"]) for e in edges}) == result["graph_edges_nonzero"]
    for edge in edges:
        a, b = edge["label_a"], edge["label_b"]
        assert errors[a,b] == int(edge["a_to_b"]) and errors[b,a] == int(edge["b_to_a"])
        assert errors[a,b] + errors[b,a] == int(edge["weight"])
    assert sum(int(r["weight"]) for r in edges) == sum(errors.values())

    def score(book):
        return sum(count for (a,b),count in errors.items() if book[a][0] == book[b][0])

    for name, book in books.items():
        assert set(book) == set(classes) and set(book.values()) == {f"{i:02d}" for i in range(77)}
        n = score(book)
        assert n == result["codebooks"][name]["same_prefix_errors"]
        assert n/sum(errors.values()) == result["codebooks"][name]["fraction_of_errors"]
        if name[0] == "R":
            ordered = list(classes)
            random.Random(int(name[1:])).shuffle(ordered)
            assert book == {label:f"{i:02d}" for i,label in enumerate(ordered)}
        if name[0] in "CD":
            sign = 1 if name[0] == "C" else -1
            assert sign * (n - score(books["R"+name[1:]])) >= 0
            # Recompute each possible swap without the optimized group-mass formula.
            for a, b in combinations(classes, 2):
                trial = book.copy()
                trial[a], trial[b] = book[b], book[a]
                assert sign * (score(trial) - n) <= 0, (name, a, b)
        print(f"{name:>3}  {n:4d} / {sum(errors.values())}  ({n/sum(errors.values()):.2%})")
    print("Verified splits, OOF counts, graph, mappings and pairwise local optima.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("pilot_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    args = parser.parse_args()
    verify(args.data_dir, args.out_dir)
