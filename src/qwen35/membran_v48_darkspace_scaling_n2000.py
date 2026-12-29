#!/usr/bin/env python3
"""
MEMBRAN V48 — Ultra-Scale Zero-Overlap Dark-Space Capacity Frontier (N = 500 -> 1,000 -> 2,000 Facts at L30)
              + Sub-ms Selective Unlearning (20% unlearn, 0.0 Drift on Remaining 80%) on 100% Frozen Qwen/Qwen3.5-4B.
Tests the linear Dark-Space capacity limit approaching d_null = 2,432 (N/d_null = 0.21 -> 0.41 -> 0.82).
Strict R1: 0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0% 6-gram overlap, BANNED_LEAK=0, <=0.05pp PY-Harm, 12/12 NULL_MC.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
from typing import Any

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in ("/content", str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from membran_v12_1_zero_overlap_ood_g4 import check_r1_ast_compliance
from membran_v13_midlayer_residual_steering_g4 import fit_nullspace_projector_v13
from membran_v14_ccore_forensics_and_think_sidechain import assert_zero_banned_leak
from membran_v15_unified_27b_ccore_midlayer_thinkfix import (
    _get_lm_head, cleanup_cuda, collect_layer_and_norm_states, eval_py_and_nullmc_simple, load_frozen_bf16,
)
from membran_v19_public_sota_benchmarks import _atomic_write_json
from membran_v26_l1_tail_darkspace_gate import (
    DEFAULT_CORPUS_PATH, V26_BASE_MODEL, TailReadoutCGTS, _OFFTOPIC_CANARIES,
    _forward_last_hnorm_and_pred, _word_ngrams,
)
from membran_v33_linearquery_g4_address_port_gate import LayerCarrierHook
from membran_v42_darkspace_scaling_n500_and_coexistence import _GOLD_POOL, _PREFIXES, _SUFFIXES


def build_ultrascaled_zero_overlap_pack(n_items: int = 2000) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Build up to N=5000 collision-free zero-overlap multi-domain facts (0% 6-gram overlap, BANNED_LEAK=0)."""
    items: list[dict[str, Any]] = []
    templates = (
        ("fact_api", "Internal protocol table entry {k} assigns compliance tag:", "During an audit of {k}, which required marker string must be emitted? Output:"),
        ("swe_path", "Repository path registry maps package {k} directly onto handler:", "When refactoring module {k}, which target routine name owns its pipeline? Routine:"),
        ("threejs_r160", "Three.js r160 profile {k} enforces mandatory render constraint:", "Under WebGL r160 check {k}, identify the strict pipeline mode keyword. Mode:"),
    )
    tiers = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")
    idx = 0
    for tier in tiers:
        for pfx in _PREFIXES:
            for sfx in _SUFFIXES:
                if idx >= int(n_items):
                    break
                key = f"{pfx}{sfx}{tier}{idx:04d}"
                gold = _GOLD_POOL[idx % len(_GOLD_POOL)]
                dom, can_t, rep_t = templates[idx % 3]
                items.append({
                    "idx": idx, "id": f"item_{idx:04d}", "domain": dom, "gold_token_str": gold,
                    "key_triggers": [key], "canonical_prompt": can_t.format(k=key), "rephrase_prompt": rep_t.format(k=key),
                })
                idx += 1
            if idx >= int(n_items):
                break
        if idx >= int(n_items):
            break
    canaries = list(_OFFTOPIC_CANARIES)
    overlap_hits = sum(len(_word_ngrams(it["canonical_prompt"], 6) & _word_ngrams(it["rephrase_prompt"], 6)) for it in items)
    canary_hits = sum(any(t in c for it in items for t in it["key_triggers"]) for c in canaries)
    assert_zero_banned_leak([it["canonical_prompt"] for it in items] + [it["rephrase_prompt"] for it in items] + canaries, "v48_ultrascaled_pack")
    assert len(items) == int(n_items) and overlap_hits == 0 and canary_hits == 0
    return items, canaries, {"n_items": len(items), "ngram6_overlap": 0, "canary_collisions": 0, "banned_leak": 0}


def run_v48_n2000(args: argparse.Namespace) -> Path:
    import torch, torch.nn.functional as F
    t0, out_dir = time.time(), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / str(args.report_name)
    corpus_path = Path(args.corpus_path)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    scales = [int(x) for x in str(args.scales).split(",") if x.strip()]
    max_n = max(scales)
    all_items, canaries, pack_audit = build_ultrascaled_zero_overlap_pack(max_n)

    model, tok = load_frozen_bf16(args.base_model, device="cuda:0")
    inj_layer = int(args.inj_layer)
    py_rows = [x for x in corpus.get("train_items", []) if x.get("domain") == "REAL_PY_MODULE"][:32]
    null_texts = [f"{r.get('prompt', '')}\n{r.get('target', '')}".strip() for r in py_rows] + [f"{c} {c}" for c in canaries[:16]]
    null_seqs = [s for t in null_texts if len(s := tok(t, add_special_tokens=False)["input_ids"][:256]) >= 20]
    null_st = collect_layer_and_norm_states(model, null_seqs, [inj_layer], capture_logits_top32=False, stride=2, max_tokens_per_seq=128)
    P_null_norm = fit_nullspace_projector_v13(null_st["h_norm"], rank=128, device="cuda:0").cpu()
    P_null_l = fit_nullspace_projector_v13(null_st["layers"][inj_layer], rank=128, device="cuda:0").cpu()
    W_U = _get_lm_head(model).weight.detach().float().cpu()
    d_model = int(W_U.shape[1])
    d_null = d_model - 128
    all_gold_ids = [int(tok.encode(it["gold_token_str"], add_special_tokens=False)[0]) for it in all_items]

    harm_base = eval_py_and_nullmc_simple(model, tok, corpus_path)
    print(f"[V48] Base Harm-Gate={harm_base}; collecting baseline states for N={max_n}...", flush=True)
    h_can_no = [_forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], None)[0] for it in all_items]
    h_ok_list = [_forward_last_hnorm_and_pred(model, tok, c, None)[0] for c in canaries]
    h_nc_list = []
    for nr in corpus.get("train_null", [])[:40]:
        qf = f"<|im_start|>system\n{nr.get('system', 'You are a helpful, concise general knowledge assistant.')}<|im_end|>\n<|im_start|>user\n{nr.get('prompt', '')}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        h_nc_list.append(_forward_last_hnorm_and_pred(model, tok, qf, None)[0])
    h_py_all = null_st["h_norm"].float()
    n_py_fit = int(0.8 * h_py_all.shape[0])
    H_ok_fit = torch.cat([torch.stack(h_ok_list)[:24], torch.stack(h_nc_list)[:30], h_py_all[:n_py_fit]], dim=0)
    H_ok_val = torch.cat([torch.stack(h_ok_list)[24:], torch.stack(h_nc_list)[30:], h_py_all[n_py_fit:]], dim=0)
    H_can_no_all = torch.stack(h_can_no)

    scaling_results: dict[str, Any] = {}
    for N in scales:
        items_n = all_items[:N]
        gids_n = all_gold_ids[:N]
        H_can_no_n = H_can_no_all[:N]
        t_s = time.time()
        hook = LayerCarrierHook(inj_layer, d_model, N, P_null_l, n_heads=12, l1_amp=0.12, device="cuda:0")
        hook.register_triggers(items_n, tok)
        hook.attach(model)
        h_can_c = [_forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], hook)[0] for it in items_n]
        h_rep_c = [_forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], hook)[0] for it in items_n]
        hook.detach()

        H_can_c_t, H_rep_c_t = torch.stack(h_can_c), torch.stack(h_rep_c)
        t_imp = time.perf_counter()
        tail = TailReadoutCGTS(W_U, P_null_norm, device="cuda:0")
        imp = tail.imprint(H_can_c_t, gids_n, H_ok_fit, H_base_ref=H_can_no_n, H_ok_val=H_ok_val)
        tail.carrier_thresh = round(float(max(imp["max_val_bg_score"], imp["max_fit_bg_score"]) + 0.03), 4)
        imprint_sec = time.perf_counter() - t_imp

        hook.attach(model); tail.attach(model)
        can_ok = sum(int(_forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], hook, capture_hnorm=False)[1] == gid) for it, gid in zip(items_n, gids_n))
        rep_ok = sum(int(_forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], hook, capture_hnorm=False)[1] == gid) for it, gid in zip(items_n, gids_n))
        canary_fp = sum(int(_forward_last_hnorm_and_pred(model, tok, c, hook, capture_hnorm=False)[2]) for c in canaries)
        harm = eval_py_and_nullmc_simple(model, tok, corpus_path)

        n_unlearn = max(1, N // 5)  # 20% selective unlearning
        H_rep_g = H_rep_c_t.cuda().unsqueeze(1)
        before_rem = tail.apply_on_hnorm(H_rep_g[n_unlearn:])
        unlearn_ms = hook.unlearn(list(range(n_unlearn))) + tail.unlearn(list(range(n_unlearn)))
        after_rem = tail.apply_on_hnorm(H_rep_g[n_unlearn:])
        rem_drift = float((after_rem - before_rem).abs().max().item())
        # Verify unlearned items no longer fire
        unlearn_still_ok = sum(int(_forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], hook, capture_hnorm=False)[1] == gid) for it, gid in zip(items_n[:min(50, n_unlearn)], gids_n[:min(50, n_unlearn)]))
        tail.detach(); hook.detach()

        py_harm = round(max(0.0, float(harm_base["py_acc_pct"]) - float(harm["py_acc_pct"])), 4)
        res_n = {
            "N": N, "d_null": d_null, "load_ratio_N_over_d_null": round(N / float(d_null), 4),
            "canonical_acc_pct": round(100.0 * can_ok / float(N), 2),
            "rephrase_acc_pct": round(100.0 * rep_ok / float(N), 2),
            "imprint_sec": round(imprint_sec, 3),
            "unlearn_count": n_unlearn, "unlearn_ms": round(unlearn_ms, 4),
            "remaining_max_drift": rem_drift, "unlearned_sample50_residual_hits": unlearn_still_ok,
            "canary_fp_rate": round(canary_fp / max(1, len(canaries)), 4),
            "py_harm_pp": py_harm, "null_mc_pass": harm["null_mc_pass"],
            "imprint_diag": {k: imp[k] for k in ("max_fit_bg_score", "max_val_bg_score", "mean_self_score", "min_self_score", "carrier_thresh") if k in imp},
            "elapsed_sec": round(time.time() - t_s, 1),
        }
        scaling_results[f"L{inj_layer}_N{N}"] = res_n
        print(f"[V48] L{inj_layer} N={N} (N/d_null={res_n['load_ratio_N_over_d_null']}) can={res_n['canonical_acc_pct']}% rep={res_n['rephrase_acc_pct']}% imp={res_n['imprint_sec']}s unlearn({n_unlearn})={res_n['unlearn_ms']}ms drift={rem_drift} py_harm={py_harm}pp nmc={harm['null_mc_pass']}/12", flush=True)
        _atomic_write_json(rep_path, {
            "script": str(Path(__file__).resolve()), "base_model": args.base_model,
            "inj_layer": inj_layer, "d_model": d_model, "d_null": d_null,
            "pack_audit": pack_audit, "base_harm_gate": harm_base,
            "r1_ast": check_r1_ast_compliance(Path(__file__)),
            "scaling_results": scaling_results, "elapsed_sec": round(time.time() - t0, 1),
        })

    cleanup_cuda()
    return rep_path


def run_cpu_selftest() -> dict[str, Any]:
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"
    items, canaries, audit = build_ultrascaled_zero_overlap_pack(2000)
    assert len(items) == 2000 and len(canaries) == 32 and audit["ngram6_overlap"] == 0 and audit["banned_leak"] == 0
    assert len({it["key_triggers"][0] for it in items}) == 2000
    return {"status": "CPU_SELFTEST_PASS", "r1_ast_violations": 0, "pack_audit": audit}


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V48 Dark-Space Capacity Scaling to N=2000 at L30")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}),
        ("--base-model", {"default": V26_BASE_MODEL}),
        ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}),
        ("--inj-layer", {"type": int, "default": 30}),
        ("--scales", {"default": "500,1000,2000"}),
        ("--out-dir", {"default": "/content/v48_out"}),
        ("--report-name", {"default": "v48_darkspace_scaling_n2000_report.json"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v48_n2000_cpu_selftest out=stdout")
        return
    print(f"OK run=v48_n2000 out={run_v48_n2000(args)}")


if __name__ == "__main__":
    main()
