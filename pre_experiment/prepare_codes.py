"""BANKING77 train-only preprocessing and fixed codebook design. Python 3.10+, stdlib.

python prepare_codes.py --data-dir pilot_data --pilot-json pilot.json --out-dir prepared
Input files from pilot.py: train.csv under --data-dir and stdout captured as pilot.json.
No training examples from the course test split, dev or calibration are used for TF-IDF.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import math
import random
import re

K, N_FOLDS, SPLIT_SEED = 77, 5, 42
MAP_SEEDS = (17, 29, 43)
TRAIN_SHA256 = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"


def normalize(text):
    return " ".join(text.casefold().split())


def load_inputs(csv_path, pilot_json):
    if sha256(csv_path.read_bytes()).hexdigest() != TRAIN_SHA256:
        raise ValueError("Expected the original PolyAI train.csv from pilot.py. Check revision or line endings.")
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    template = json.loads(pilot_json.read_text(encoding="utf-8"))["templates"]["00-76"]["template"]
    # The PolyAI GitHub categories.json and Hugging Face ClassLabel use different orders.
    labels_by_id = {int(k): name.replace(" ", "_")
                    for k, name in re.findall(r"^(\d{2}) (.+)$", template, re.MULTILINE)}
    assert set(labels_by_id) == set(range(K))
    labels = [labels_by_id[i] for i in range(K)]
    assert len(rows) == 10003 and set(labels) == {r["category"] for r in rows}
    index = {label: i for i, label in enumerate(labels)}
    return [normalize(r["text"]) for r in rows], [index[r["category"]] for r in rows], labels


def split_data(texts, y):
    groups = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)
    single = [[] for _ in range(K)]
    duplicate = [[] for _ in range(K)]
    for members in groups.values():
        label = y[members[0]]
        if len({y[i] for i in members}) > 1:
            raise ValueError("Ambiguous duplicate labels. Recheck grouping before splitting.")
        (single if len(members) == 1 else duplicate)[label].append(members)
    split, folds = ["train"] * len(y), [-1] * len(y)
    rng = random.Random(SPLIT_SEED)
    fold_rng = random.Random(SPLIT_SEED)
    for label in range(K):
        unique = single[label]
        rng.shuffle(unique)
        assert len(unique) >= 20
        for j in range(20):
            split[unique[j][0]] = "dev" if j < 10 else "calib"
        # Put duplicate groups first. Assign intact groups to a smallest stratum fold.
        load = [0] * N_FOLDS
        for members in duplicate[label] + unique[20:]:
            least = min(load)
            fold = fold_rng.choice([f for f, n in enumerate(load) if n == least])
            for i in members:
                folds[i] = fold
            load[fold] += len(members)
        assert min(load) > 0 and max(load) - min(load) <= 1
    assert Counter(split) == {"train": 8463, "dev": 770, "calib": 770}
    for part in ("dev", "calib"):
        assert Counter(y[i] for i, s in enumerate(split) if s == part) == {j: 10 for j in range(K)}
    for members in groups.values():
        assert len({(split[i], folds[i]) for i in members}) == 1
        if len(members) > 1:
            assert split[members[0]] == "train"
    assert all((folds[i] >= 0) == (s == "train") for i, s in enumerate(split))
    return split, folds, sum(len(ids) > 1 for ids in groups.values())


def word_counts(text):
    words = re.findall(r"\b\w+\b", text)
    result = Counter(words)
    result.update(a + " " + b for a, b in zip(words, words[1:]))
    return result


def unit(vector):
    norm = math.sqrt(math.fsum(v * v for v in vector.values())) or 1.0
    return {k: v / norm for k, v in vector.items()}


def oof_predict(texts, y, folds):
    # Drop both holdouts before building any vocabulary or estimating IDF.
    counts = {i: word_counts(texts[i]) for i, f in enumerate(folds) if f >= 0}
    pred = {}
    for fold in range(N_FOLDS):
        fit = [i for i in counts if folds[i] != fold]
        valid = [i for i in counts if folds[i] == fold]
        df = Counter()
        for i in fit:
            df.update(counts[i].keys())
        idf = {w: 1 + math.log((len(fit) + 1) / (n + 1)) for w, n in df.items()}

        def vector(i):
            return unit({w: c * idf[w] for w, c in counts[i].items() if w in idf})

        centers = [defaultdict(float) for _ in range(K)]
        for i in fit:
            for w, v in vector(i).items():
                centers[y[i]][w] += v
        inverted = defaultdict(list)
        for label, center in enumerate(centers):
            # Normalizing the sum is equivalent to normalizing the centroid.
            assert center
            for w, v in unit(center).items():
                inverted[w].append((label, v))
        for i in valid:
            score = [0.0] * K
            for w, v in vector(i).items():
                for label, coeff in inverted[w]:
                    score[label] += coeff * v
            pred[i] = max(range(K), key=score.__getitem__)  # ties go to lower HF ID
    assert set(pred) == set(counts)
    return pred


def confusion_graph(y, pred):
    directed = Counter((y[i], guess) for i, guess in pred.items() if y[i] != guess)
    w = [[directed[a, b] + directed[b, a] for b in range(K)] for a in range(K)]
    edges = sorted(((a, b, w[a][b]) for a in range(K) for b in range(a+1, K) if w[a][b]),
                   key=lambda e: (-e[2], e[0], e[1]))
    assert sum(count for _, _, count in edges) == sum(directed.values())
    return w, directed, edges


def within(order, w):
    # order[code] = HF class. Every ten codes share a prefix, except the final seven.
    return sum(w[a][b] for i, a in enumerate(order)
               for b in order[i+1:10*(1+i//10)])


def improve(initial, w, sign):
    """Best improving pair swap until a local optimum. Ties use ascending code pair."""
    order = initial.copy()
    value = within(order, w)
    trace = [value]
    while True:
        # group_mass[a][g] = weight from class a to every member of group g.
        group_mass = [[0] * 8 for _ in range(K)]
        for a in range(K):
            for position, b in enumerate(order):
                group_mass[a][position // 10] += w[a][b]
        best, pair = 0, None
        for i, a in enumerate(order):
            g = i // 10
            for j in range((g+1)*10, K):
                b, h = order[j], j // 10
                gain = (group_mass[a][h] - group_mass[a][g] +
                        group_mass[b][g] - group_mass[b][h] - 2*w[a][b])
                if sign * gain > best:
                    best, pair = sign * gain, (i, j)
        if pair is None:
            break
        i, j = pair
        order[i], order[j] = order[j], order[i]
        value += sign * best
        assert value == within(order, w)
        trace.append(value)
    assert sorted(order) == list(range(K))
    return order, trace


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(data_dir, pilot_json, out):
    texts, y, labels = load_inputs(data_dir / "train.csv", pilot_json)
    split, folds, duplicates = split_data(texts, y)
    pred = oof_predict(texts, y, folds)
    w, directed, edges = confusion_graph(y, pred)
    total_errors = sum(directed.values())
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"split.csv", ("row_id", "label_id", "label", "split", "oof_fold"),
              ((i, y[i], labels[y[i]], split[i], f if f >= 0 else "") for i, f in enumerate(folds)))
    write_csv(out/"oof_predictions.csv", ("row_id", "oof_fold", "true_id", "pred_id"),
              ((i, folds[i], y[i], pred[i]) for i in sorted(pred)))
    write_csv(out/"confusions.csv", ("label_a", "label_b", "weight", "a_to_b", "b_to_a"),
              ((labels[a], labels[b], count, directed[a,b], directed[b,a]) for a,b,count in edges))
    codebooks = {"L": list(range(K))}
    traces = {}
    for seed in MAP_SEEDS:
        order = list(range(K))
        random.Random(seed).shuffle(order)
        codebooks[f"R{seed}"] = order
        for name, sign in (("C", 1), ("D", -1)):
            key = f"{name}{seed}"
            codebooks[key], traces[key] = improve(order, w, sign)
    mappings = {}
    metrics = {}
    for name, order in codebooks.items():
        mappings[name] = {labels[label_id]: f"{code:02d}" for code, label_id in enumerate(order)}
        assert len(mappings[name]) == K and len(set(mappings[name].values())) == K
        n = within(order, w)
        metrics[name] = {"same_prefix_errors": n, "fraction_of_errors": n / total_errors,
                         "improving_swaps": len(traces.get(name, [n]))-1}
    save_json(out/"codebooks.json", mappings)
    save_json(out/"swap_traces.json", traces)
    report = {
        "scope": "训练集内部五折 TF-IDF 最近类中心预实验。仅用于构建编号，非 Qwen 或下游测试结果。",
        "row_id": "Zero-based record index of original train.csv, excluding header.",
        "train_sha256": TRAIN_SHA256,
        "split_seed": SPLIT_SEED, "map_seeds": MAP_SEEDS,
        "split_sizes": dict(Counter(split)), "duplicate_groups_in_train": duplicates,
        "fold_sizes": [folds.count(f) for f in range(N_FOLDS)],
        "oof_n": len(pred), "oof_errors": total_errors,
        "oof_accuracy": (len(pred)-total_errors)/len(pred),
        "graph_edges_nonzero": len(edges),
        "top5_confusions": [{"a": labels[a], "b": labels[b], "weight": count} for a,b,count in edges[:5]],
        "objective": "Sum undirected error weights within a shared tens digit. C maximizes and D minimizes from matched R, using local pair swaps.",
        "codebooks": metrics,
    }
    save_json(out/"summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("pilot_data"))
    parser.add_argument("--pilot-json", type=Path, help="default: <data-dir>/pilot.json")
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    args = parser.parse_args()
    run(args.data_dir, args.pilot_json or args.data_dir/"pilot.json", args.out_dir)
