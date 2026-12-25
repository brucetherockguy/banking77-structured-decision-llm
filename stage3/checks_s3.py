"""Preflight numerical, gradient, tokenization, and GPU VRAM verification for Stage 3."""
from pathlib import Path
import json, math, os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import torch
import transformers
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model

from decision import Codec, batch, dataset, gold_tree, pos, train_loss
from run import load_base
from .config import MODEL, OUT, load_negative_pairs, make_spec, require, verify_prior_integrity, write
from .train_s3 import compute_step_loss, encode_permuted_epoch
from .eval_s3 import load_mmlu_cases, prepare_mmlu


def test_tiny_numerical():
    """Verify zero-coefficient exact equivalence, positive aux losses, and finite gradients on tiny Qwen3."""
    torch.manual_seed(101)
    cfg = Qwen3Config(
        vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, intermediate_size=48, eos_token_id=89, pad_token_id=88,
        attention_dropout=0.0,
    )
    base_ref = Qwen3ForCausalLM(cfg).eval()
    base_ref.requires_grad_(False)

    import copy
    peft_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj', 'gate_proj'],
    )
    model = get_peft_model(copy.deepcopy(base_ref), peft_cfg)
    # Perturb lora_B slightly so P_theta != P_ref and LoRA gradients are active on both matrices
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_B' in n:
                p.normal_(0.0, 0.05)
    model.eval()

    digits = torch.tensor([11, 3, 10, 9, 5, 31, 19, 13, 0, 2])
    # Include both same-branch (00 vs 05) and cross-branch + last-branch-7 (76 vs 17, 12 vs 74)
    rows = [(0, [5, 6, 7], 0), (1, [6, 7, 8, 9], 76), (2, [4, 5], 12)]
    x, m, y = batch(rows, 88, 'cpu')
    neg_lookup = torch.arange(77)
    neg_lookup[0] = 5    # same tens branch
    neg_lookup[76] = 17  # cross branch
    neg_lookup[12] = 74  # into 7x branch (mask >= 7 check)

    params = [p for p in model.parameters() if p.requires_grad]

    def loss_and_grads(fn):
        model.zero_grad(set_to_none=True)
        val, t_val, a_val = fn()
        val.backward()
        grads = [p.grad.detach().clone() for p in params]
        require(all(torch.isfinite(g).all().item() for g in grads), 'non-finite gradient')
        return val.detach(), t_val, a_val, grads

    # Reference original Tree loss from decision.py
    model.zero_grad(set_to_none=True)
    ref_tree = train_loss(model, x, m, y, digits, 89, 'Tree')
    ref_tree.backward()
    ref_grads = [p.grad.detach().clone() for p in params]

    # 1. Negative loss with weight=0.0 (even with force_aux=True!) must match gold_tree & its gradients
    zero_neg_spec = dict(make_spec('LHN', 101), neg_weight=0.0)
    v0, _, a0, g0 = loss_and_grads(lambda: compute_step_loss(model, x, m, y, digits, zero_neg_spec, neg_lookup=neg_lookup, force_aux=True))
    torch.testing.assert_close(v0, ref_tree.detach(), atol=1e-6, rtol=1e-6)
    require(a0.item() > 0.0, 'pairwise softplus loss should be strictly positive')
    for ga, gb in zip(g0, ref_grads, strict=True):
        torch.testing.assert_close(ga, gb, atol=1e-6, rtol=1e-6)

    # 2. KL loss with weight=0.0 (even with force_aux=True!) must match gold_tree & its gradients,
    #    and disable_adapter() must match standalone base_ref to exact 0
    zero_kl_spec = dict(make_spec('LKL', 101), kl_weight=0.0)
    vk0, _, ak0, gk0 = loss_and_grads(lambda: compute_step_loss(model, x, m, y, digits, zero_kl_spec, force_aux=True))
    vk_ext, _, ak_ext, _ = loss_and_grads(lambda: compute_step_loss(model, x, m, y, digits, zero_kl_spec, force_aux=True, ref_model=base_ref))
    torch.testing.assert_close(vk0, ref_tree.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ak0, ak_ext, atol=1e-7, rtol=1e-7)
    require(ak0.item() > 0.0, 'KL with perturbed LoRA must be strictly positive')
    for ga, gb in zip(gk0, ref_grads, strict=True):
        torch.testing.assert_close(ga, gb, atol=1e-6, rtol=1e-6)

    # 3. Non-zero weights produce distinct gradients
    _, _, _, g_neg = loss_and_grads(lambda: compute_step_loss(model, x, m, y, digits, make_spec('LHN', 101), neg_lookup=neg_lookup))
    _, _, _, g_kl = loss_and_grads(lambda: compute_step_loss(model, x, m, y, digits, make_spec('LKL', 101)))
    require(any((ga - gb).abs().max().item() > 1e-5 for ga, gb in zip(g_neg, ref_grads)), 'LHN grad did not change')
    require(any((ga - gb).abs().max().item() > 1e-5 for ga, gb in zip(g_kl, ref_grads)), 'LKL grad did not change')


def run_gpu_preflight():
    """Full preflight on remote RTX 4090D: integrity, token boundaries, permutation invariance, and worst-case VRAM."""
    verify_prior_integrity()
    test_tiny_numerical()

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = 'left'
    base_codec = Codec(tok, 'L')
    ds = dataset()
    neg = load_negative_pairs()

    # Check permuted encoding on 64 training items
    perm_sample = encode_permuted_epoch(tok, base_codec, ds['train'][:64], seed=101, epoch=1)
    orig_sample = {r[0]: r for r in base_codec.encode(ds['train'][:64])}
    require(all(perm_sample[k][2] == orig_sample[k][2] for k in perm_sample), 'permuted gold code changed')
    require(any(perm_sample[k][1] != orig_sample[k][1] for k in perm_sample), 'permutation did not change prompt tokens')

    # Check all 1,531 MMLU prompts & 4 candidate token boundaries
    cases = load_mmlu_cases()
    _, candidates, mmlu_proto = prepare_mmlu(tok, cases)

    # Probe worst-case VRAM & step speed on the 4 longest training examples for LHN and LKL
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 unavailable')
    encoded_all = base_codec.encode(ds['train'])
    longest4 = sorted(encoded_all, key=lambda r: len(r[1]), reverse=True)[:4]
    # Force cross-branch negatives on all 4 longest items so all 4 enter the 2nd forward pass
    hard_lookup = torch.tensor(neg['hard'], dtype=torch.long, device='cuda')

    transformers.set_seed(101)
    model = load_base(MODEL)
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj', 'gate_proj'],
    )
    model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    digits = torch.tensor(base_codec.digits, device='cuda')

    # Check at initialization (lora_B == 0): KL(P_ref || P_theta) must be 0.0
    x, m, y = batch(longest4, tok.pad_token_id, 'cuda')
    model.eval()
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        _, _, init_kl = compute_step_loss(model, x, m, y, digits, make_spec('LKL', 101))
    require(abs(init_kl.item()) < 1e-5, f'initial KL should be ~0, got {init_kl.item()}')

    vram_probe = {}
    recommended_micro = 4
    for grp in ('LHN', 'LKL'):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss, tl, al = compute_step_loss(model, x, m, y, digits, make_spec(grp, 101), neg_lookup=hard_lookup)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        vram_probe[grp] = dict(
            max_seq_len=max(len(r[1]) for r in longest4),
            loss=float(loss.detach()),
            tree_loss=float(tl),
            aux_loss=float(al),
            grad_norm=gn,
            peak_GiB_micro4=round(peak_gib, 3),
        )
        opt.zero_grad(set_to_none=True)
        if peak_gib > 19.5:
            recommended_micro = 2
    if recommended_micro == 2:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x2, m2, y2 = batch(longest4[:2], tok.pad_token_id, 'cuda')
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss2, _, _ = compute_step_loss(model, x2, m2, y2, digits, make_spec('LHN', 101), neg_lookup=hard_lookup)
        loss2.backward()
        vram_probe['LHN_micro2_peak_GiB'] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        opt.zero_grad(set_to_none=True)

    del opt, model, params
    torch.cuda.empty_cache()

    report = dict(
        status='preflight_passed',
        gpu=torch.cuda.get_device_name(),
        negative_pairs=77,
        mmlu_n=mmlu_proto['n'],
        mmlu_subjects=mmlu_proto['n_subjects'],
        mmlu_candidates=mmlu_proto['candidate_token_ids'],
        mmlu_max_tokens=mmlu_proto['max_tokens'],
        init_kl_at_zero_lora=float(init_kl),
        vram_probe=vram_probe,
        recommended_micro=recommended_micro,
    )
    write(OUT / 'preflight.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == '__main__':
    run_gpu_preflight()
