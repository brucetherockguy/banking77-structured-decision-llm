"""Stage 3 LoRA trainer for order perturbation, random/hard negatives, and KL regularization."""
from pathlib import Path
import argparse, hashlib, json, math, os, random, sys, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
import torch.nn.functional as F
import transformers, peft
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from decision import Codec, DATA, batch, dataset, gold_tree, pos, predict, summarize
from run import load_base, tick
from .config import (
    INPUTS, MODEL, RUNS, digest, load_negative_pairs, make_spec, require, write, SEEDS,
)


def encode_permuted_epoch(tok, base_codec, raw_train, seed, epoch):
    """Permute the 77 'code + intent' option lines per example while keeping code mapping L invariant."""
    prompts = []
    metas = []
    for row_id, text, category in raw_train:
        display = base_codec.labels.copy()
        random.Random(f'LP:{seed}:{epoch}:{row_id}').shuffle(display)
        options = '\n'.join(base_codec.book[c] + ' ' + c.replace('_', ' ') for c in display)
        content = 'Classify the banking query. Reply with the intent code only.\n' + options + '\nQuery: ' + text
        rendered = tok.apply_chat_template(
            [dict(role='user', content=content)],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        prompts.append(rendered)
        metas.append((row_id, int(base_codec.book[category])))
    encoded = {}
    for i in range(0, len(prompts), 128):
        ids_chunk = tok(prompts[i:i + 128], add_special_tokens=False)['input_ids']
        for (row_id, target), ids in zip(metas[i:i + 128], ids_chunk, strict=True):
            if len(ids) + 3 > 768:
                raise ValueError(f'Permuted example {row_id} exceeds 768 tokens ({len(ids) + 3})')
            encoded[row_id] = (row_id, ids, target)
    return encoded


def tree_path_logprobs(model, x, mask, gold, neg_codes, digits, compute_neg=True):
    """
    Compute full two-digit tree log-probabilities for gold and negative codes:
      log P(ab | x) = log q(a | x) + log q(b | x, a)
    Returns (tree_loss, pair_loss, logp_pos, logp_neg).
    """
    bsz = x.shape[0]
    idx = torch.arange(bsz, device=x.device)
    a_pos, b_pos = gold // 10, gold % 10
    xx_pos = torch.cat((x, digits[a_pos][:, None]), dim=1)
    mm = F.pad(mask, (0, 1), value=1)
    p_mm = pos(mm)

    logits_pos = model(input_ids=xx_pos, attention_mask=mm, position_ids=p_mm, use_cache=False, logits_to_keep=2).logits
    root_logits = logits_pos[:, 0].index_select(1, digits[:8]).float()
    root_logp = root_logits.log_softmax(dim=-1)

    arange10 = torch.arange(10, device=x.device)[None, :]
    child_pos_logits = logits_pos[:, 1].index_select(1, digits).float()
    mask_pos = (a_pos[:, None] == 7) & (arange10 >= 7)
    child_pos_logp = child_pos_logits.masked_fill(mask_pos, -torch.inf).log_softmax(dim=-1)

    logp_pos = root_logp[idx, a_pos] + child_pos_logp[idx, b_pos]
    tree_loss = -logp_pos.mean()

    if not compute_neg or neg_codes is None:
        zero = tree_loss.detach() * 0.0
        return tree_loss, zero, logp_pos, None

    a_neg, b_neg = neg_codes // 10, neg_codes % 10
    child_neg_unit_logp = child_pos_logp[idx, b_neg].clone()
    diff = (a_neg != a_pos).nonzero(as_tuple=True)[0]
    if diff.numel() > 0:
        xx_neg = torch.cat((x[diff], digits[a_neg[diff]][:, None]), dim=1)
        mm_neg = mm[diff]
        p_neg = p_mm[diff]
        devices = ['cuda'] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            logits_neg = model(
                input_ids=xx_neg,
                attention_mask=mm_neg,
                position_ids=p_neg,
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, 0]
        c_neg = logits_neg.index_select(1, digits).float()
        m_neg = (a_neg[diff][:, None] == 7) & (arange10 >= 7)
        c_neg_logp = c_neg.masked_fill(m_neg, -torch.inf).log_softmax(dim=-1)
        child_neg_unit_logp[diff] = c_neg_logp[torch.arange(diff.numel(), device=x.device), b_neg[diff]]

    logp_neg = root_logp[idx, a_neg] + child_neg_unit_logp
    pair_loss = F.softplus(logp_neg - logp_pos).mean()
    return tree_loss, pair_loss, logp_pos, logp_neg


def kl_tree_loss(model, x, mask, gold, digits, compute_kl=True, ref_model=None):
    """
    Compute original Tree loss plus position-averaged full-vocabulary KL(P_ref || P_theta)
    on the two answer token positions under gold prefix [x, digits[a_pos]].
    """
    a_pos = gold // 10
    xx = torch.cat((x, digits[a_pos][:, None]), dim=1)
    mm = F.pad(mask, (0, 1), value=1)
    p_mm = pos(mm)

    ref_logits = None
    if compute_kl:
        if ref_model is not None:
            with torch.no_grad():
                ref_logits = ref_model(
                    input_ids=xx, attention_mask=mm, position_ids=p_mm, use_cache=False, logits_to_keep=2
                ).logits.detach()
        else:
            was_training = model.training
            model.eval()
            with model.disable_adapter(), torch.no_grad():
                ref_logits = model(
                    input_ids=xx, attention_mask=mm, position_ids=p_mm, use_cache=False, logits_to_keep=2
                ).logits.detach()
            model.train(was_training)
        require(not ref_logits.requires_grad, 'reference logits must not require grad')

    logits = model(input_ids=xx, attention_mask=mm, position_ids=p_mm, use_cache=False, logits_to_keep=2).logits
    tree_loss = gold_tree(logits, digits, gold)
    if not compute_kl:
        return tree_loss, tree_loss.detach() * 0.0

    log_p_theta = logits.float().log_softmax(dim=-1)
    log_p_ref = ref_logits.float().log_softmax(dim=-1)
    kl_per_pos = F.kl_div(log_p_theta, log_p_ref, reduction='none', log_target=True).sum(dim=-1)
    kl_loss = kl_per_pos.mean()
    return tree_loss, kl_loss


def compute_step_loss(model, x, mask, gold, digits, spec, neg_lookup=None, force_aux=False, ref_model=None):
    neg_w = float(spec.get('neg_weight', 0.0))
    kl_w = float(spec.get('kl_weight', 0.0))
    require(not (neg_w > 0 and kl_w > 0), 'cannot enable both negative loss and KL simultaneously')
    if spec.get('neg_kind') is not None:
        require(neg_lookup is not None, 'missing negative lookup tensor')
        neg_codes = neg_lookup[gold]
        require(not torch.any(neg_codes == gold).item(), 'negative code equals gold code')
        tree_loss, aux_loss, _, _ = tree_path_logprobs(
            model, x, mask, gold, neg_codes, digits, compute_neg=(neg_w != 0.0 or force_aux)
        )
        total = tree_loss + neg_w * aux_loss
        return total, tree_loss.detach(), aux_loss.detach()
    if spec.get('objective') == 'TreeKL' or kl_w != 0.0:
        tree_loss, aux_loss = kl_tree_loss(
            model, x, mask, gold, digits, compute_kl=(kl_w != 0.0 or force_aux), ref_model=ref_model
        )
        total = tree_loss + kl_w * aux_loss
        return total, tree_loss.detach(), aux_loss.detach()
    # Standard Tree loss (used by LP order-perturbation training)
    tree_loss, aux_loss, _, _ = tree_path_logprobs(model, x, mask, gold, None, digits, compute_neg=False)
    return tree_loss, tree_loss.detach(), aux_loss.detach()


@torch.inference_mode()
def evaluate_dev(model, rows, pad_id, digits, directory, name, eval_batch=4):
    model.eval()
    t0 = tick()
    batches = [rows[i:i + eval_batch] for i in range(0, len(rows), eval_batch)]
    ys, outputs = [], []
    for chunk in batches:
        x, m, y = batch(chunk, pad_id, 'cuda')
        preds = predict(model, x, m, digits)
        outputs.append({k: v.cpu() for k, v in preds.items()})
        ys.append(y.cpu())
    t1 = tick()
    y = torch.cat(ys)
    preds = {k: torch.cat([d[k] for d in outputs]) for k in outputs[0]}
    summary = summarize(preds, y)
    summary['tree_examples_sec'] = len(rows) / (t1 - t0)
    write(directory / f'{name}.json', summary)
    with (directory / f'{name}.jsonl').open('w', encoding='utf-8') as f:
        for i, (row_id, _, target) in enumerate(rows):
            rec = {'row_id': row_id, 'gold_code': target, **{k: v[i].tolist() for k, v in preds.items()}}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return summary, preds['tree']


def run_training(group, seed, micro=4, eval_batch=4, effective=32, epochs=2, lr=1e-4):
    spec = make_spec(group, seed)
    directory = RUNS / spec['run']
    require(not directory.exists(), f'output directory already exists: {directory}')
    directory.mkdir(parents=True, exist_ok=False)

    def emit(**kw):
        row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **kw)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        with (directory / 'events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU required')
    torch.cuda.reset_peak_memory_stats()

    # Exact RNG initialization sequence matching run.py
    transformers.set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = 'left'
    codec = Codec(tok, spec['book'])
    digits = torch.tensor(codec.digits, device='cuda')
    ds = dataset()
    model = load_base(MODEL)

    base_trainrows = codec.encode(ds['train'])
    devrows = codec.encode(ds['dev'])

    neg_info = None
    neg_lookup = None
    if spec['neg_kind'] is not None:
        neg_data = load_negative_pairs()
        vec = neg_data[spec['neg_kind']]
        neg_lookup = torch.tensor(vec, dtype=torch.long, device='cuda')
        neg_info = dict(kind=spec['neg_kind'], weight=spec['neg_weight'], pairs_sha256=neg_data['sha256'])

    args_record = dict(
        model=MODEL, mode='train', out=str(directory), objective=spec['objective'],
        book=spec['book'], micro=micro, effective=effective, eval_batch=eval_batch,
        epochs=epochs, lr=lr, seed=seed, limit=0, checkpoint=False,
    )
    manifest = dict(
        args=args_record,
        stage3_spec=spec,
        negative_config=neg_info,
        label_by_code=[codec.labels[v] for v in codec.code_to_label],
        template=codec.template,
        versions=dict(
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            peft=peft.__version__,
            cuda=torch.version.cuda,
        ),
        gpu=torch.cuda.get_device_name(),
        hashes={
            str(p): digest(p) for p in [
                Path('run.py'), Path('decision.py'), Path(__file__),
                DATA / 'split.csv', DATA / 'codebooks.json', DATA / 'train.csv',
                Path(MODEL) / 'config.json', INPUTS / 'negative_pairs.csv',
            ]
        },
    )
    write(directory / 'manifest.json', manifest)
    write(directory / 'objective.json', dict(design=spec, negative_config=neg_info, source_sha256=digest(__file__)))
    emit(event='loaded', gpu=manifest['gpu'], spec=spec)

    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj', 'gate_proj'],
    )
    model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    require(all('lora_' in n for n, p in model.named_parameters() if p.requires_grad), 'non-LoRA trainable param')

    batches_per_epoch = math.ceil(len(base_trainrows) / effective)
    total_steps = batches_per_epoch * epochs
    require(total_steps == 530, f'expected 530 optimizer steps, got {total_steps}')
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(total_steps * 0.05)), total_steps)
    emit(event='train_start', n_train=len(base_trainrows), n_dev=len(devrows),
         trainable=sum(p.numel() for p in params), steps=total_steps)

    t0 = tick()
    best = -1.0
    bestepoch = 0
    step = 0

    for epoch in range(1, epochs + 1):
        # Build exact same minibatch schedule of row_ids as run.py
        order = list(base_trainrows)
        random.Random(seed + epoch).shuffle(order)
        groups = []
        for i in range(0, len(order), effective * 10):
            bucket = sorted(order[i:i + effective * 10], key=lambda r: len(r[1]))
            groups.extend([bucket[j:j + effective] for j in range(0, len(bucket), effective)])
        random.Random(seed + 1000 + epoch).shuffle(groups)

        if spec['order_perturb']:
            permuted_map = encode_permuted_epoch(tok, codec, ds['train'], seed, epoch)
            groups = [[permuted_map[r[0]] for r in g] for g in groups]

        model.train()
        start = tick()
        nseen = 0
        for grp in groups:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            total_val = 0.0
            tree_val = 0.0
            aux_val = 0.0
            for j in range(0, len(grp), micro):
                chunk = grp[j:j + micro]
                x, m, y = batch(chunk, codec.tok.pad_token_id, 'cuda')
                w = len(chunk) / len(grp)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    loss, t_loss, a_loss = compute_step_loss(model, x, m, y, digits, spec, neg_lookup=neg_lookup)
                (loss * w).backward()
                total_val += float(loss.detach()) * w
                tree_val += float(t_loss) * w
                aux_val += float(a_loss) * w
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            nseen += len(grp)
            if step in (1, 2, 5, 10) or step % 10 == 0 or step == total_steps:
                now = tick()
                emit(
                    event='step', epoch=epoch, step=step, total=total_steps,
                    loss=total_val, tree_loss=tree_val, aux_loss=aux_val,
                    grad_norm=norm.item(), train_examples_sec=nseen / (now - start),
                    peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    elapsed_sec=round(now - t0, 2), lr=scheduler.get_last_lr()[0],
                )
                start = now
                nseen = 0

        results, _ = evaluate_dev(model, devrows, codec.tok.pad_token_id, digits, directory, f'dev{epoch}', eval_batch=eval_batch)
        emit(event='eval', split=f'dev{epoch}', **results)
        score = results['tree']['macro_f1']
        # Strict > guarantees ties pick the earlier epoch, matching run.py
        if score > best:
            best = score
            bestepoch = epoch
            model.save_pretrained(directory / 'best', safe_serialization=True)
            write(directory / 'selection.json', dict(epoch=epoch, criterion='dev_macro_f1', value=score))

    done = dict(
        best_epoch=bestepoch,
        best_score=best,
        steps=step,
        training_wall_s=tick() - t0,
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
    )
    write(directory / 'done.json', done)
    emit(event='done', out=str(directory), **done)
    return done


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=['LP', 'LRN', 'LHN', 'LKL'], required=True)
    ap.add_argument('--seed', type=int, choices=list(SEEDS), required=True)
    ap.add_argument('--micro', type=int, default=4)
    ap.add_argument('--eval-batch', type=int, default=4)
    args = ap.parse_args()
    run_training(args.group, args.seed, micro=args.micro, eval_batch=args.eval_batch)
