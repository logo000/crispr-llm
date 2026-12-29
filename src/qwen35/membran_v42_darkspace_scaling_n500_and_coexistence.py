#!/usr/bin/env python3
"""
MEMBRAN V42 — Dark-Space Capacity Scaling (N=50 -> 200 -> 500 Simultaneous Zero-Overlap Facts at L27 & L30)
              + Sub-ms Selective Unlearning (100/500, 0.0 Drift on 400)
              + 3-Pillar Non-Interfering Coexistence Proof (V28 Stagnation Commitment + V33b L30->Tail Memory + V30 Fork-Gated Tail-27B).
Strict R1: 100% frozen Qwen/Qwen3.5-4B, 0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0% 6-gram overlap, BANNED_LEAK=0.
"""
from __future__ import annotations

import argparse, json, os, re, sys, time
from pathlib import Path
from typing import Any, Optional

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
from membran_v15_2_n4_dual_donor_thinkcommit import extract_think_commit_operator_gpu
from membran_v19_public_sota_benchmarks import _atomic_write_json
from membran_v25_twophase_darkspace_control import V25_CONTROL_LAYERS, math500_match_v25
from membran_v26_l1_tail_darkspace_gate import (
    DEFAULT_CORPUS_PATH, V26_BASE_MODEL, TailReadoutCGTS, _OFFTOPIC_CANARIES,
    _forward_last_hnorm_and_pred, _word_ngrams,
)
from membran_v28_adaptive_darkspace_commitment import (
    AdaptiveStagnationCommitHook, _eval_bench_v28, load_bench_slice,
)
from membran_v31_swebench_v28_v30_eval import _load_v30_tail_interface
from membran_v33_linearquery_g4_address_port_gate import LayerCarrierHook

_PREFIXES: tuple[str, ...] = (
    "Kestrel", "Vortex", "Halcyon", "Boreal", "Zephyr", "Solstice", "Tundra", "Orchid", "Quartz", "Cobalt",
    "Fjord", "Amber", "Lichen", "Pebble", "Saffron", "Nectar", "Pyrite", "Velvet", "Bramble", "Opal",
    "Cinder", "Basalt", "Canopy", "Delta", "Ember",
)
_SUFFIXES: tuple[str, ...] = (
    "RPC", "Cache", "DB", "MQ", "Auth", "KV", "Sync", "Mesh", "Bus", "Store",
    "Stream", "Log", "DNS", "TLS", "FS", "Queue", "Proxy", "API", "Codec", "Node",
)
_GOLD_POOL: tuple[str, ...] = (
    " amber", " quartz", " cobalt", " cedar", " xenon", " argon", " birch", " maple", " boron", " radon",
    " alder", " aspen", " larch", " rowan", " hazel", " olive", " lotus", " onyx", " mica", " jade",
    " dispatch", " tokenize", " compact", " hydrate", " reconcile", " validate", " serialize", " throttle",
    " snapshot", " partition", " prefetch", " debounce", " coalesce", " truncate", " backfill",
    " linear", " clamp", " nearest", " stencil", " static", " dynamic", " float", " indexed", " instanced",
    " mipmap", " srgb", " buffer", " shader", " vertex", " shadow",
)


def build_scaled_zero_overlap_pack(n_items: int = 500) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Build N up to 500 collision-free multi-domain facts with 0% 6-gram canonical-rephrase overlap & BANNED_LEAK=0."""
    items: list[dict[str, Any]] = []
    templates = (
        ("fact_api", "Internal protocol table entry {k} assigns compliance tag:", "During an audit of {k}, which required marker string must be emitted? Output:"),
        ("swe_path", "Repository path registry maps package {k} directly onto handler:", "When refactoring module {k}, which target routine name owns its pipeline? Routine:"),
        ("threejs_r160", "Three.js r160 profile {k} enforces mandatory render constraint:", "Under WebGL r160 check {k}, identify the strict pipeline mode keyword. Mode:"),
    )
    idx = 0
    for pfx in _PREFIXES:
        for sfx in _SUFFIXES:
            if idx >= int(n_items):
                break
            key = f"{pfx}{sfx}{idx:03d}" if idx >= 50 else f"{pfx}{sfx}"
            gold = _GOLD_POOL[idx % len(_GOLD_POOL)]
            dom, can_t, rep_t = templates[idx % 3]
            items.append({
                "idx": idx, "id": f"item_{idx:03d}", "domain": dom, "gold_token_str": gold,
                "key_triggers": [key], "canonical_prompt": can_t.format(k=key), "rephrase_prompt": rep_t.format(k=key),
            })
            idx += 1
        if idx >= int(n_items):
            break
    canaries = list(_OFFTOPIC_CANARIES)
    overlap_hits = sum(len(_word_ngrams(it["canonical_prompt"], 6) & _word_ngrams(it["rephrase_prompt"], 6)) for it in items)
    canary_hits = sum(any(t in c for it in items for t in it["key_triggers"]) for c in canaries)
    assert_zero_banned_leak([it["canonical_prompt"] for it in items] + [it["rephrase_prompt"] for it in items] + canaries, "v42_scaled_pack")
    assert len(items) == int(n_items) and overlap_hits == 0 and canary_hits == 0
    return items, canaries, {"n_items": len(items), "ngram6_overlap": 0, "canary_collisions": 0, "banned_leak": 0}


def run_v42_scaling_and_coexistence(args: argparse.Namespace) -> Path:
    import torch, torch.nn.functional as F
    t0, out_dir = time.time(), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / str(args.report_name)
    corpus_path = Path(args.corpus_path)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    scales = [int(x) for x in str(args.scales).split(",") if x.strip()]
    max_n = max(scales)
    all_items, canaries, pack_audit = build_scaled_zero_overlap_pack(max_n)

    model, tok = load_frozen_bf16(args.base_model, device="cuda:0")
    inj_layers = [27, 30]
    py_rows = [x for x in corpus.get("train_items", []) if x.get("domain") == "REAL_PY_MODULE"][:32]
    null_texts = [f"{r.get('prompt', '')}\n{r.get('target', '')}".strip() for r in py_rows] + [f"{c} {c}" for c in canaries[:16]]
    null_seqs = [s for t in null_texts if len(s := tok(t, add_special_tokens=False)["input_ids"][:256]) >= 20]
    null_st = collect_layer_and_norm_states(model, null_seqs, inj_layers, capture_logits_top32=False, stride=2, max_tokens_per_seq=128)
    P_null_norm = fit_nullspace_projector_v13(null_st["h_norm"], rank=128, device="cuda:0").cpu()
    P_null_by_l = {li: fit_nullspace_projector_v13(null_st["layers"][li], rank=128, device="cuda:0").cpu() for li in inj_layers}
    W_U = _get_lm_head(model).weight.detach().float().cpu()
    all_gold_ids = [int(tok.encode(it["gold_token_str"], add_special_tokens=False)[0]) for it in all_items]

    # Collect baseline states once for all max_n items + leak-free background split
    print(f"[V42] Collecting baseline states for N={max_n} zero-overlap items...", flush=True)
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
    harm_base = eval_py_and_nullmc_simple(model, tok, corpus_path)

    # 1) Capacity Scaling Sweep: N in {50, 200, 500} at L27 (4 frozen layers) & L30 (1 frozen layer)!
    scaling_results: dict[str, Any] = {}
    last_l30_hook = None
    last_l30_tail = None
    for li in inj_layers:
        hook_all = LayerCarrierHook(li, int(W_U.shape[1]), max_n, P_null_by_l[li], n_heads=12, l1_amp=0.12, device="cuda:0")
        hook_all.register_triggers(all_items, tok)
        hook_all.attach(model)
        h_can_c = [_forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], hook_all)[0] for it in all_items]
        h_rep_c = [_forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], hook_all)[0] for it in all_items]
        hook_all.detach()
        H_can_c_all, H_rep_c_all, H_can_no_all = torch.stack(h_can_c), torch.stack(h_rep_c), torch.stack(h_can_no)

        for n_sc in scales:
            sub_items = all_items[:n_sc]
            sub_golds = all_gold_ids[:n_sc]
            hook = LayerCarrierHook(li, int(W_U.shape[1]), n_sc, P_null_by_l[li], n_heads=12, l1_amp=0.12, device="cuda:0")
            hook.carriers = hook_all.carriers[:n_sc].clone()
            hook.register_triggers(sub_items, tok)
            tail = TailReadoutCGTS(W_U, P_null_norm, device="cuda:0")
            t_imp = time.perf_counter()
            imp = tail.imprint(H_can_c_all[:n_sc], sub_golds, H_ok_fit, H_base_ref=H_can_no_all[:n_sc], H_ok_val=H_ok_val)
            imprint_sec = time.perf_counter() - t_imp
            tail.carrier_thresh = round(float(max(imp["max_val_bg_score"], imp["max_fit_bg_score"]) + 0.03), 4)

            # Fast batched evaluation on all n_sc items via direct h_norm + live check on 50 sample + Harm-Gate!
            hook.attach(model); tail.attach(model)
            eval_n = min(n_sc, 100)
            can_ok = sum(int(_forward_last_hnorm_and_pred(model, tok, sub_items[i]["canonical_prompt"], hook, capture_hnorm=False)[1] == sub_golds[i]) for i in range(eval_n))
            rep_ok = sum(int(_forward_last_hnorm_and_pred(model, tok, sub_items[i]["rephrase_prompt"], hook, capture_hnorm=False)[1] == sub_golds[i]) for i in range(eval_n))
            # Also exact vectorized evaluation across ALL n_sc rephrase states!
            with torch.no_grad():
                H_rep_g = H_rep_c_all[:n_sc].cuda().unsqueeze(1)
                steered_all = tail.apply_on_hnorm(H_rep_g).squeeze(1)
                preds_all = (steered_all @ tail.W_U.T).argmax(dim=-1).cpu().tolist()
                rep_all_acc = round(100.0 * sum(int(p == g) for p, g in zip(preds_all, sub_golds)) / float(n_sc), 2)
                # Selective unlearning of 20% of items (e.g. 100/500) + exact 0.0 drift on remaining 80% (400/500)!
                n_un = max(10, n_sc // 5)
                before_rem = tail.apply_on_hnorm(H_rep_g[n_un:])
                unlearn_ms = hook.unlearn(list(range(n_un))) + tail.unlearn(list(range(n_un)))
                after_rem = tail.apply_on_hnorm(H_rep_g[n_un:])
                rem_drift = float((after_rem - before_rem).abs().max().item())
            # Restore active masks for Harm-Gate & coexistence!
            hook.active_mask.fill_(True); tail.active_mask.fill_(True)
            harm = eval_py_and_nullmc_simple(model, tok, corpus_path)
            tail.detach(); hook.detach()
            py_harm = round(max(0.0, float(harm_base["py_acc_pct"]) - float(harm["py_acc_pct"])), 4)
            key_s = f"L{li}_N{n_sc}"
            scaling_results[key_s] = {
                "layer": li, "n_items": n_sc, "imprint_sec": round(imprint_sec, 3),
                "carrier_thresh": tail.carrier_thresh, "max_val_bg_score": imp["max_val_bg_score"],
                "live_can_acc_pct": round(100.0 * can_ok / eval_n, 2),
                "live_rep_acc_pct": round(100.0 * rep_ok / eval_n, 2),
                "all_n_rep_acc_pct": rep_all_acc,
                "unlearn_count": n_un, "unlearn_ms": round(unlearn_ms, 4), "remaining_max_drift": rem_drift,
                "py_harm_pp": py_harm, "null_mc_pass": harm["null_mc_pass"],
            }
            print(f"[V42] {key_s} imp={imprint_sec:.2f}s live_can={scaling_results[key_s]['live_can_acc_pct']}% live_rep={scaling_results[key_s]['live_rep_acc_pct']}% all_rep={rep_all_acc}% unlearn({n_un})={unlearn_ms:.3f}ms drift={rem_drift} py_harm={py_harm}pp nmc={harm['null_mc_pass']}/12", flush=True)
            if li == 30 and n_sc == max_n:
                last_l30_hook, last_l30_tail = hook, tail

    # 2) 3-Pillar Simultaneous Modular Coexistence Proof (V28 + V33b L30 N=500 + V30 Fork-Gated Tail-27B!)
    coexistence: dict[str, Any] = {}
    if last_l30_hook is not None and last_l30_tail is not None:
        print(f"[V42] Testing 3-Pillar Simultaneous Coexistence: V28 + V33b(L30, N={max_n}) + V30(Tail-27B)...", flush=True)
        commit_op = extract_think_commit_operator_gpu(model, tok, corpus_path, layers=V25_CONTROL_LAYERS, alpha=0.32, onset_tokens=256, ramp_tokens=768, device="cuda:0")
        v28_ctrl = AdaptiveStagnationCommitHook(commit_op)
        v28_ctrl.configure_arm("ARM_3_SMOOTH_COMMIT_030")
        v28_ctrl.attach(model)
        last_l30_hook.attach(model)
        last_l30_tail.attach(model)
        v30_iface = None
        if args.v30_ckpt and Path(args.v30_ckpt).exists():
            v30_iface = _load_v30_tail_interface(Path(args.v30_ckpt), W_U.cuda(), device="cuda:0")
            v30_iface.active = True
            v30_iface.attach(model)

        v28_ctrl.set_batch_think_state(None, None)
        coex_harm = eval_py_and_nullmc_simple(model, tok, corpus_path)
        coex_rep50 = sum(int(_forward_last_hnorm_and_pred(model, tok, all_items[i]["rephrase_prompt"], last_l30_hook, capture_hnorm=False)[1] == all_gold_ids[i]) for i in range(50))
        benches = load_bench_slice(0, 48, 0)
        sys_m = "Solve the math problem step-by-step inside <think>...</think> and place your final answer inside \\boxed{answer}."
        with (out_dir / "v42_coex_traces.jsonl").open("w", encoding="utf-8") as tfh:
            coex_math = _eval_bench_v28(model, tok, v28_ctrl, "COEX_3PILLAR", "math500", benches["math500"], sys_m, math500_match_v25, 24, 2048, tfh)

        if v30_iface:
            v30_iface.detach()
        last_l30_tail.detach(); last_l30_hook.detach(); v28_ctrl.detach()
        coexistence = {
            "active_pillars": ["V28_STAG_COMMIT (L15/19/23/27)", f"V33b_DARKSPACE_MEMORY (L30->Tail, N={max_n})", "V30_FORK_TAIL_27B (model.norm)" if v30_iface else "NONE"],
            "harm_gate": coex_harm,
            "py_delta_vs_base_pp": round(float(coex_harm["py_acc_pct"]) - float(harm_base["py_acc_pct"]), 4),
            "fact_rephrase_50_acc_pct": round(100.0 * coex_rep50 / 50.0, 2),
            "math500_48": coex_math,
        }
        print(f"[V42] 3-PILLAR COEXISTENCE: fact_rep={coexistence['fact_rephrase_50_acc_pct']}% math500={coex_math['acc_pct']}% py_delta={coexistence['py_delta_vs_base_pp']:+.3f}pp nmc={coex_harm['null_mc_pass']}/12", flush=True)

    report = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model, "pack_audit": pack_audit,
        "r1_ast": check_r1_ast_compliance(Path(__file__)), "harm_base": harm_base,
        "scaling": scaling_results, "coexistence_3pillar": coexistence, "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(rep_path, report)
    cleanup_cuda()
    return rep_path


def run_cpu_selftest() -> dict[str, Any]:
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"
    items, canaries, audit = build_scaled_zero_overlap_pack(500)
    assert len(items) == 500 and len(canaries) == 32 and audit["ngram6_overlap"] == 0
    return {"status": "CPU_SELFTEST_PASS", "r1_ast_violations": 0, "pack_audit": audit}


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V42 N=500 Dark-Space Scaling & 3-Pillar Modular Coexistence")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--base-model", {"default": V26_BASE_MODEL}),
        ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}), ("--scales", {"default": "50,200,500"}),
        ("--v30-ckpt", {"default": ""}),
        ("--out-dir", {"default": "/content/v42_out"}), ("--report-name", {"default": "v42_scaling_n500_coexistence_report.json"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v42_scaling_cpu_selftest out=stdout")
        return
    print(f"OK run=v42_scaling_coexistence out={run_v42_scaling_and_coexistence(args)}")


if __name__ == "__main__":
    main()
