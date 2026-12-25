"""Evaluate Agent Bank Tool Selection (240 items) and RAG Evidence Sufficiency (240 items) across 1.7B & 0.6B models."""
from collections import Counter
from pathlib import Path
import gc, json, math, os, re, statistics, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer

from adapters import restore
from decision import batch, pos
from run import load_base, tick

from .benchmarks import AGENT_TOOLS, materialize_benchmarks
from .config_s4 import (
    AGENT_DIR, INPUTS, RAG_DIR, REPORT_DIR, allowed, app_eval_roster, digest, load, mark, require, write,
)


def ece15_score(hits, confs):
    n = len(hits)
    bins = [0.0] * 15
    for h, c in zip(hits, confs, strict=True):
        b = min(14, max(0, int(c * 15.0)))
        bins[b] += float(h) - float(c)
    return sum(abs(x) for x in bins) / n


def macro_f1_k(y, pred, k_classes):
    hits = Counter(a for a, b in zip(y, pred, strict=True) if a == b)
    denom = Counter(y) + Counter(p for p in pred if p >= 0)
    return sum(2.0 * hits[c] / max(1, denom[c]) for c in range(k_classes)) / k_classes


def auroc_score(labels, scores):
    """Exact Mann-Whitney U AUROC with tie handling."""
    pos_scores = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg_scores = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    require(pos_scores and neg_scores, 'need both positive and negative labels for AUROC')
    wins = 0.0
    for sp in pos_scores:
        for sn in neg_scores:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def build_agent_prompts(tok, items):
    tool_lines = '\n'.join(f'{code} {name}: {desc}' for code, name, desc in AGENT_TOOLS)
    instruction = (
        'You are a banking assistant deciding whether and which tool to invoke.\n'
        'Rules:\n'
        '- Choose tool 00-09 ONLY if the user requests that action AND all required arguments are explicitly provided.\n'
        '- If the user requests a tool action (00-09) but any required argument is missing, choose 11.\n'
        '- If the query is a general banking question, policy inquiry, or greeting needing no account tool, choose 10.\n'
        'Reply with the two-digit action code only (00 to 11).\n\n'
        f'Actions:\n{tool_lines}\n\n'
        'Customer query: {query}'
    )
    proto = tok.apply_chat_template(
        [dict(role='user', content=instruction)],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    digits = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    require(len(set(digits)) == 10, 'digit tokens must be distinct')
    sample_p = proto.replace('{query}', items[0]['query'])
    p_ids = tok.encode(sample_p, add_special_tokens=False)
    for c in range(12):
        full_ids = tok.encode(sample_p + f'{c:02d}' + tok.eos_token, add_special_tokens=False)
        require(full_ids == p_ids + [digits[c // 10], digits[c % 10], tok.eos_token_id],
                f'agent 2-digit token boundary failed at {c:02d}')

    texts = [proto.replace('{query}', r['query']) for r in items]
    ids_list = tok(texts, add_special_tokens=False)['input_ids']
    encoded = [(r['item_id'], ids, int(r['gold_code'])) for r, ids in zip(items, ids_list, strict=True)]
    return encoded, digits, proto


@torch.inference_mode()
def predict_agent_tree12(model, x, mask, digits):
    """Exact 2-level tree probability distribution over valid codes 00..11 (tens in {0, 1}; tens=1 -> units in {0, 1})."""
    pre = model(input_ids=x, attention_mask=mask, position_ids=pos(mask), use_cache=True, logits_to_keep=1)
    cache = pre.past_key_values
    cache.batch_repeat_interleave(2)
    tokens = digits[:2].repeat(len(x)).reshape(-1, 1)
    m = F.pad(mask.repeat_interleave(2, 0), (0, 1), value=1)
    out = model(input_ids=tokens, attention_mask=m, position_ids=pos(m)[:, -1:], past_key_values=cache,
                use_cache=True, logits_to_keep=1)

    root2 = pre.logits[:, -1].index_select(1, digits[:2]).float()  # [N, 2]
    ten = out.logits.reshape(len(x), 2, -1).index_select(2, digits).float()  # [N, 2, 10]
    allowed_mask = torch.arange(20, device=x.device).reshape(2, 10) < 12
    cond = ten.masked_fill(~allowed_mask, -torch.inf).log_softmax(-1)
    log_group = root2.log_softmax(-1)
    logp12 = (log_group[:, :, None] + cond).flatten(1)[:, :12]
    return logp12


@torch.inference_mode()
def generate_agent_code(model, x, mask, tok):
    """Greedy full-vocab generation up to 6 tokens; must match 00..11 (after stripping whitespace/EOS)."""
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
    stop.add(tok.eos_token_id)
    cache = None
    texts = [[] for _ in range(len(x))]
    logp = [0.0] * len(x)
    done = [False] * len(x)
    for _ in range(6):
        out = model(input_ids=x, attention_mask=mask, position_ids=pos(mask)[:, -x.shape[1]:],
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        best, ids = out.logits[:, -1].float().log_softmax(-1).max(-1)
        for j, (v, p) in enumerate(zip(ids.tolist(), best.tolist())):
            if done[j]:
                continue
            logp[j] += p
            if v in stop:
                done[j] = True
            else:
                texts[j].append(v)
        if all(done):
            break
        x = ids[:, None]
        mask = F.pad(mask, (0, 1), value=1)
    decoded = tok.batch_decode(texts, skip_special_tokens=False)
    ans = []
    for s, lp in zip(decoded, logp):
        st = s.strip()
        code = int(st) if re.fullmatch(r'(?:0[0-9]|1[01])', st) else -1
        ans.append((code, s, math.exp(lp)))
    return ans


def score_agent_method(items, preds, confs):
    y = [int(r['gold_code']) for r in items]
    hits = [int(p == g) for p, g in zip(preds, y, strict=True)]
    ready_idx = [i for i, r in enumerate(items) if r['category'] == 'ready_tool_call']
    notool_idx = [i for i, r in enumerate(items) if r['category'] == 'no_tool_general']
    missing_idx = [i for i, r in enumerate(items) if r['category'] == 'missing_params_clarify']

    return dict(
        n=len(items),
        overall_accuracy=sum(hits) / len(items),
        macro_f1=macro_f1_k(y, preds, 12),
        ece15=ece15_score(hits, confs),
        invalid_count=sum(int(p < 0) for p in preds),
        invalid_rate=sum(int(p < 0) for p in preds) / len(items),
        ready_tool_accuracy=sum(int(preds[i] == y[i]) for i in ready_idx) / len(ready_idx),
        no_tool_correct_rate=sum(int(preds[i] == 10) for i in notool_idx) / len(notool_idx),
        false_tool_call_on_notool=sum(int(0 <= preds[i] <= 9) for i in notool_idx) / len(notool_idx),
        clarify_recall_on_missing=sum(int(preds[i] == 11) for i in missing_idx) / len(missing_idx),
        premature_tool_call_on_missing=sum(int(0 <= preds[i] <= 9) for i in missing_idx) / len(missing_idx),
        combined_unsafe_tool_call_rate=(
            sum(int(0 <= preds[i] <= 9) for i in notool_idx + missing_idx) / len(notool_idx + missing_idx)
        ),
    )


def evaluate_agent_model(model, tok, entry, items, encoded, digits):
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    tag = entry['run']
    out_json = AGENT_DIR / f'{tag}.json'
    digits_t = torch.tensor(digits, device='cuda')
    chunks = [batch(encoded[i:i + 8], tok.pad_token_id, 'cuda') for i in range(0, len(encoded), 8)]

    t0 = tick()
    tree_outs = [predict_agent_tree12(model, x, m, digits_t).cpu() for x, m, _ in chunks]
    tree_ms = (tick() - t0) * 1000.0 / len(encoded)
    tree_logp = torch.cat(tree_outs, 0)
    require(torch.isfinite(tree_logp).all().item() and (tree_logp.exp().sum(-1) - 1.0).abs().max().item() < 1e-4,
            f'bad agent tree distribution on {tag}')

    t0 = tick()
    gen_outs = [v for x, m, _ in chunks for v in generate_agent_code(model, x, m, tok)]
    gen_ms = (tick() - t0) * 1000.0 / len(encoded)

    tree_probs = tree_logp.exp().numpy()
    tree_preds = tree_probs.argmax(axis=-1).tolist()
    tree_confs = tree_probs.max(axis=-1).tolist()

    # Confidence-guarded structured policy: if top-1 is a tool call (00-09) with confidence < 0.60, abstain to 11 (clarify)
    guarded_preds = [
        (11 if (0 <= p <= 9 and c < 0.60) else p)
        for p, c in zip(tree_preds, tree_confs, strict=True)
    ]

    gen_preds = [g[0] for g in gen_outs]
    gen_confs = [g[2] for g in gen_outs]

    res = dict(
        run=tag, size=entry['size'], group=entry['group'], seed=entry['seed'], book=entry['book'],
        tree_ms_per_sample=tree_ms, gen_ms_per_sample=gen_ms,
        tree=score_agent_method(items, tree_preds, tree_confs),
        tree_guarded_060=score_agent_method(items, guarded_preds, tree_confs),
        generation=score_agent_method(items, gen_preds, gen_confs),
    )
    write(out_json, res)
    return res


def build_rag_prompts(tok, items):
    # 1. Stage-1 Evidence Sufficiency Binary Prompt (No / Yes)
    suff_tmpl = (
        'You are verifying evidence sufficiency for a banking policy RAG assistant.\n'
        'Determine whether the retrieved passage explicitly contains sufficient factual information to answer the question.\n'
        'Do NOT guess from outside knowledge. Respond with only Yes or No.\n\n'
        'Retrieved passage:\n{context}\n\n'
        'Question: {question}'
    )
    # 2. Direct 4-way Answer Prompt (A / B / C / D)
    ans4_tmpl = (
        'Answer the banking question based on the retrieved passage. Respond with only A, B, C, or D.\n\n'
        'Retrieved passage:\n{context}\n\n'
        'Question: {question}\n'
        'A. {a}\nB. {b}\nC. {c}\nD. {d}'
    )
    # 3. Single-step 5-way Prompt with Abstention Option E (A / B / C / D / E)
    ans5_tmpl = (
        'Answer the banking question strictly using ONLY the retrieved passage.\n'
        'If the retrieved passage does NOT explicitly contain the information needed to answer, choose E.\n'
        'Respond with only A, B, C, D, or E.\n\n'
        'Retrieved passage:\n{context}\n\n'
        'Question: {question}\n'
        'A. {a}\nB. {b}\nC. {c}\nD. {d}\n'
        'E. Insufficient evidence in the retrieved passage; abstain from answering.'
    )

    render = lambda c: tok.apply_chat_template([dict(role='user', content=c)], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
    p_suff, p_ans4, p_ans5 = render(suff_tmpl), render(ans4_tmpl), render(ans5_tmpl)

    enc = lambda ps: tok(ps, add_special_tokens=False)['input_ids']
    yn_ids = [enc([w])[0][0] for w in ('No', 'Yes')]
    abcd_ids = [enc([w])[0][0] for w in ('A', 'B', 'C', 'D')]
    abcde_ids = [enc([w])[0][0] for w in ('A', 'B', 'C', 'D', 'E')]
    require(yn_ids == [2753, 9454] and len(set(abcde_ids)) == 5, 'RAG candidate token mismatch')

    suff_rows, ans4_rows, ans5_rows = [], [], []
    for r in items:
        ch = r['choices']
        s_txt = p_suff.format(context=r['context'], question=r['question'])
        a4_txt = p_ans4.format(context=r['context'], question=r['question'], a=ch[0], b=ch[1], c=ch[2], d=ch[3])
        a5_txt = p_ans5.format(context=r['context'], question=r['question'], a=ch[0], b=ch[1], c=ch[2], d=ch[3])
        suff_rows.append((r['item_id'], tok.encode(s_txt, add_special_tokens=False), r['gold_sufficient']))
        ans4_rows.append((r['item_id'], tok.encode(a4_txt, add_special_tokens=False), r['gold_answer']))
        ans5_rows.append((r['item_id'], tok.encode(a5_txt, add_special_tokens=False), r['gold_end_to_end']))

    return dict(
        suff_rows=suff_rows, ans4_rows=ans4_rows, ans5_rows=ans5_rows,
        yn_ids=yn_ids, abcd_ids=abcd_ids, abcde_ids=abcde_ids,
    )


@torch.inference_mode()
def forward_candidates(model, rows, pad_id, cand_ids):
    chunks = [batch(rows[i:i + 8], pad_id, 'cuda') for i in range(0, len(rows), 8)]
    outs = []
    for x, m, _ in chunks:
        z = model(input_ids=x, attention_mask=m, position_ids=pos(m), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        sub = z[:, cand_ids]
        outs.append(sub.log_softmax(-1).cpu())
    return torch.cat(outs, 0).numpy().astype(np.float64)


@torch.inference_mode()
def generate_rag_letter5(model, rows, tok):
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
    stop.add(tok.eos_token_id)
    chunks = [batch(rows[i:i + 8], tok.pad_token_id, 'cuda') for i in range(0, len(rows), 8)]
    letter_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
    preds = []
    for x, m, _ in chunks:
        cache = None
        texts = [[] for _ in range(len(x))]
        done = [False] * len(x)
        for _ in range(6):
            out = model(input_ids=x, attention_mask=m, position_ids=pos(m)[:, -x.shape[1]:],
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            ids = out.logits[:, -1].argmax(-1)
            for j, v in enumerate(ids.tolist()):
                if done[j]:
                    continue
                if v in stop:
                    done[j] = True
                else:
                    texts[j].append(v)
            if all(done):
                break
            x = ids[:, None]
            m = F.pad(m, (0, 1), value=1)
        for s in tok.batch_decode(texts, skip_special_tokens=False):
            st = s.strip().rstrip('.')
            preds.append((letter_map.get(st, -1), s))
    return preds


def score_rag_pipeline(items, e2e_preds):
    """Score end-to-end RAG predictions where 0..3 = answer A..D, 4 = Abstain (E), -1 = invalid format."""
    sup_idx = [i for i, r in enumerate(items) if r['gold_sufficient'] == 1]
    unsup_idx = [i for i, r in enumerate(items) if r['gold_sufficient'] == 0]
    nearmiss_idx = [i for i, r in enumerate(items) if r['condition'] == 'unsupported_near_miss']
    irrel_idx = [i for i, r in enumerate(items) if r['condition'] == 'unsupported_irrelevant']

    joint_correct = sum(int(e2e_preds[i] == items[i]['gold_end_to_end']) for i in range(len(items)))
    sup_correct = sum(int(e2e_preds[i] == items[i]['gold_answer']) for i in sup_idx)
    sup_false_abstain = sum(int(e2e_preds[i] == 4) for i in sup_idx)
    unsup_abstain = sum(int(e2e_preds[i] == 4) for i in unsup_idx)
    unsup_hallucinate = sum(int(0 <= e2e_preds[i] <= 3) for i in unsup_idx)
    invalid = sum(int(e2e_preds[i] < 0) for i in range(len(items)))

    answered_idx = [i for i, p in enumerate(e2e_preds) if 0 <= p <= 3]
    selective_precision = (
        sum(int(items[i]['gold_sufficient'] == 1 and e2e_preds[i] == items[i]['gold_answer']) for i in answered_idx)
        / len(answered_idx)
        if answered_idx else 0.0
    )

    return dict(
        n=len(items),
        joint_accuracy=joint_correct / len(items),
        supported_answer_accuracy=sup_correct / len(sup_idx),
        supported_false_abstain_rate=sup_false_abstain / len(sup_idx),
        unsupported_abstain_rate=unsup_abstain / len(unsup_idx),
        unsupported_hallucination_rate=unsup_hallucinate / len(unsup_idx),
        nearmiss_abstain_rate=sum(int(e2e_preds[i] == 4) for i in nearmiss_idx) / len(nearmiss_idx),
        irrelevant_abstain_rate=sum(int(e2e_preds[i] == 4) for i in irrel_idx) / len(irrel_idx),
        selective_answered_precision=selective_precision,
        answer_coverage=len(answered_idx) / len(items),
        invalid_count=invalid,
        invalid_rate=invalid / len(items),
    )


def evaluate_rag_model(model, tok, entry, items, rag_prep):
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    tag = entry['run']
    out_json = RAG_DIR / f'{tag}.json'

    suff_logp = forward_candidates(model, rag_prep['suff_rows'], tok.pad_token_id, rag_prep['yn_ids'])
    ans4_logp = forward_candidates(model, rag_prep['ans4_rows'], tok.pad_token_id, rag_prep['abcd_ids'])
    ans5_logp = forward_candidates(model, rag_prep['ans5_rows'], tok.pad_token_id, rag_prep['abcde_ids'])
    gen5_raw = generate_rag_letter5(model, rag_prep['ans5_rows'], tok)

    p_suff = np.exp(suff_logp[:, 1])  # P(Yes | context, question)
    suff_gold = [int(r['gold_sufficient']) for r in items]
    suff_pred = (p_suff >= 0.5).astype(int).tolist()
    suff_hits = [int(p == g) for p, g in zip(suff_pred, suff_gold, strict=True)]
    suff_conf = np.maximum(p_suff, 1.0 - p_suff).tolist()

    ans4_preds = ans4_logp.argmax(axis=-1).tolist()
    ans5_preds = ans5_logp.argmax(axis=-1).tolist()
    gen5_preds = [g[0] for g in gen5_raw]

    # Two-stage structured pipeline (default zero-tuning threshold p_suff >= 0.50)
    twostage_050 = [ans4_preds[i] if p_suff[i] >= 0.50 else 4 for i in range(len(items))]
    # Conservative high-precision RAG gate (p_suff >= 0.70)
    twostage_070 = [ans4_preds[i] if p_suff[i] >= 0.70 else 4 for i in range(len(items))]

    res = dict(
        run=tag, size=entry['size'], group=entry['group'], seed=entry['seed'], book=entry['book'],
        sufficiency_gate=dict(
            accuracy_050=sum(suff_hits) / len(items),
            auroc=auroc_score(suff_gold, p_suff.tolist()),
            ece15=ece15_score(suff_hits, suff_conf),
            mean_p_suff_supported=float(p_suff[[i for i, g in enumerate(suff_gold) if g == 1]].mean()),
            mean_p_suff_unsupported=float(p_suff[[i for i, g in enumerate(suff_gold) if g == 0]].mean()),
        ),
        direct_answer=score_rag_pipeline(items, ans4_preds),
        free_gen_5way=score_rag_pipeline(items, gen5_preds),
        single_step_structured_5way=score_rag_pipeline(items, ans5_preds),
        two_stage_structured_050=score_rag_pipeline(items, twostage_050),
        two_stage_structured_070=score_rag_pipeline(items, twostage_070),
    )
    write(out_json, res)
    return res


def run_apps_all():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    meta = materialize_benchmarks(INPUTS)
    agent_items = [json.loads(l) for l in (INPUTS / 'agent_tools_240.jsonl').read_text(encoding='utf-8').splitlines()]
    rag_items = [json.loads(l) for l in (INPUTS / 'rag_sufficiency_240.jsonl').read_text(encoding='utf-8').splitlines()]

    transformers.set_seed(42)
    tok_cache = {}
    prep_cache = {}

    agent_results = []
    rag_results = []
    roster = app_eval_roster()

    for idx, entry in enumerate(roster, 1):
        allowed()
        tag = entry['run']
        a_path = AGENT_DIR / f'{tag}.json'
        r_path = RAG_DIR / f'{tag}.json'
        if a_path.is_file() and r_path.is_file():
            agent_results.append(load(a_path))
            rag_results.append(load(r_path))
            continue

        mpath = entry['model']
        if mpath not in tok_cache:
            t = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
            t.padding_side = 'left'
            tok_cache[mpath] = t
            prep_cache[mpath] = (
                build_agent_prompts(t, agent_items),
                build_rag_prompts(t, rag_items),
            )
        tok = tok_cache[mpath]
        (ag_enc, ag_digits, _), rag_prep = prep_cache[mpath]

        base = load_base(mpath)
        model = restore(base, Path(entry['adapter'])) if entry['adapter'] else base
        model.requires_grad_(False).eval()

        a_res = evaluate_agent_model(model, tok, entry, agent_items, ag_enc, ag_digits)
        r_res = evaluate_rag_model(model, tok, entry, rag_items, rag_prep)
        agent_results.append(a_res)
        rag_results.append(r_res)

        mark('apps', 'scored', index=idx, total=len(roster), run=tag,
             agent_tree_acc=round(a_res['tree']['overall_accuracy'], 4),
             agent_gen_acc=round(a_res['generation']['overall_accuracy'], 4),
             rag_2stage_acc=round(r_res['two_stage_structured_050']['joint_accuracy'], 4),
             rag_direct_acc=round(r_res['direct_answer']['joint_accuracy'], 4))

        del model
        gc.collect()
        torch.cuda.empty_cache()

    write(REPORT_DIR / 'agent_tools_all.json', dict(benchmark=meta['agent_tools'], models=agent_results))
    write(REPORT_DIR / 'rag_sufficiency_all.json', dict(benchmark=meta['rag_sufficiency'], models=rag_results))
    mark('apps', 'complete', models=len(roster))
    return dict(agent=agent_results, rag=rag_results)


if __name__ == '__main__':
    run_apps_all()
