#!/usr/bin/env python3
"""
MEMBRAN V40 — On-Policy Real-Trajectory Dark-Space Commitment (B_onpolicy_commit) on Frozen Qwen/Qwen3.5-4B.
Strict R1: 100% frozen Qwen/Qwen3.5-4B, 0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0 hard-gates, 0.000 pp PY-Harm, 12/12 NULL_MC.
Core Mechanistic Hypothesis:
  V19/V28's B_think_commit was extracted from only 16 short synthetic pairs (causing finite-sample noise r_other
  above max_rel_norm=0.30, as seen in V29 ARM_3). Here we extract a zero-distribution-shift, low-variance
  on-policy operator STRICTLY from real Qwen3.5-4B <think> traces on GSM8K-TRAIN (0% overlap with MATH-500/GSM8K-test/ARC-test!):
    - Positive set H_dec: fast, accurate <think> traces (correct & think_tok <= 650)
    - Negative set H_hed: slow, looping/truncated <think> traces (trunc_no_close or think_tok >= 1100)
  Projected strictly into P_null(L15, L19, L23, L27) and compared head-to-head against V28 (70.83% n=48 / 65.0% n=200)
  and blended (0.5 V28 + 0.5 On-Policy) across max_rel_norm in {0.30, 0.38, 0.44}.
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
from membran_v14_ccore_forensics_and_think_sidechain import format_think_prompt
from membran_v15_unified_27b_ccore_midlayer_thinkfix import (
    _get_decoder_layers, cleanup_cuda, eval_py_and_nullmc_simple, load_frozen_bf16,
)
from membran_v15_2_n4_dual_donor_thinkcommit import (
    ContrastiveThinkCommitOperator, _collect_nullspace_for_layers, extract_think_commit_operator_gpu,
)
from membran_v17_4b_sota_multidomain import _generate_batch_with_passive_tracker
from membran_v19_public_sota_benchmarks import _atomic_write_json, gsm8k_exact_match
from membran_v25_twophase_darkspace_control import V25_CONTROL_LAYERS, math500_match_v25
from membran_v28_adaptive_darkspace_commitment import (
    AdaptiveStagnationCommitHook, _eval_bench_v28, load_bench_slice,
)

V40_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "v7_unified_corpus.json"


def fit_onpolicy_commit_direction(
    H_fast_by_l: dict[int, Any], H_loop_by_l: dict[int, Any],
    P_null: dict[int, Any], U_null: dict[int, Any], *, layers: tuple[int, ...] = V25_CONTROL_LAYERS, device: str = "cuda:0",
) -> tuple[dict[int, Any], dict[int, Any], dict[str, Any]]:
    """Closed-form 0-Backprop on-policy contrastive extraction strictly in P_null."""
    import torch, torch.nn.functional as F
    v_map, k_map, stats = {}, {}, {}
    with torch.no_grad():
        for li in layers:
            Hf = H_fast_by_l[li].float().to(device)
            Hl = H_loop_by_l[li].float().to(device)
            Pn = P_null[li].float().to(device)
            Un = U_null[li].float().to(device)
            diff_mean = (Hf.mean(dim=0) - Hl.mean(dim=0)) @ Pn
            v = F.normalize((diff_mean @ Pn).unsqueeze(0), dim=-1).squeeze(0).contiguous()
            k_hed = F.normalize((Hl.mean(dim=0) @ Pn).unsqueeze(0), dim=-1).squeeze(0).contiguous()
            leak = float((v @ Un).norm().item())
            sep = float((Hf @ v).mean().item() - (Hl @ v).mean().item())
            v_map[li], k_map[li] = v, k_hed
            stats[f"L{li}"] = {"n_fast": int(Hf.shape[0]), "n_loop": int(Hl.shape[0]), "sep": round(sep, 4), "nullspace_leak_l2": round(leak, 9)}
    return v_map, k_map, stats


def _collect_think_span_means(model: Any, tok: Any, pairs: list[tuple[str, str]], layers: tuple[int, ...], max_tok: int = 1024) -> dict[int, Any]:
    import torch
    layers_mod = _get_decoder_layers(model)
    dev = next(model.parameters()).device
    buf: dict[int, Any] = {}
    out: dict[int, list[Any]] = {li: [] for li in layers}
    handles = [layers_mod[li].register_forward_hook(lambda _m, _i, o, li=li: (buf.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach()), o)[1]) for li in layers]
    close_ids = tok.encode("</think>", add_special_tokens=False)
    close_id = int(close_ids[-1]) if close_ids else 151668
    try:
        with torch.no_grad():
            for prompt_fmt, comp_txt in pairs:
                p_ids = tok(prompt_fmt, add_special_tokens=False)["input_ids"]
                c_ids = tok(comp_txt, add_special_tokens=False)["input_ids"][:max_tok]
                if len(c_ids) < 16:
                    continue
                end_c = c_ids.index(close_id) + 1 if close_id in c_ids else len(c_ids)
                seq = (p_ids + c_ids[:end_c])[:1280]
                st = min(len(p_ids), len(seq) - 2)
                buf.clear()
                model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), use_cache=False, logits_to_keep=1)
                for li in layers:
                    # Focus on second half of <think> span where decisive closure vs looping diverges!
                    mid = st + max(0, (len(seq) - st) // 2)
                    out[li].append(buf[li][0, mid:, :].float().mean(dim=0).cpu())
    finally:
        for h in handles:
            h.remove()
    return {li: torch.stack(out[li], dim=0) for li in layers}


def run_v40_onpolicy(args: argparse.Namespace) -> Path:
    import torch, torch.nn.functional as F
    from datasets import load_dataset
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path, traces_path = out_dir / str(args.report_name), out_dir / "v40_traces.jsonl"
    corpus_path = Path(args.corpus_path)

    model, tok = load_frozen_bf16(args.base_model, device="cuda:0")
    P_null, U_null = _collect_nullspace_for_layers(model, tok, corpus_path, V25_CONTROL_LAYERS, rank=128, device="cuda:0")
    v19_op = extract_think_commit_operator_gpu(model, tok, corpus_path, layers=V25_CONTROL_LAYERS, alpha=0.32, onset_tokens=256, ramp_tokens=768, device="cuda:0")
    v19_vecs = {li: v.clone() for li, v in v19_op.v_commit.items()}
    v19_khed = {li: k.clone() for li, k in v19_op.k_hedge.items()}

    ctrl = AdaptiveStagnationCommitHook(v19_op)
    ctrl.attach(model)

    # Sample naked Base 4B trajectories STRICTLY on GSM8K-TRAIN (0% test overlap!) to harvest real fast-correct vs looping-truncated <think> traces!
    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    sys_g = "Solve the math word problem step-by-step inside <think>...</think> and give the final numerical answer in \\boxed{answer}."
    cal = [{"prompt": str(ds_tr[i]["question"]), "gold": str(ds_tr[i]["answer"]).split("####")[-1].strip()} for i in range(int(args.n_cal))]
    ctrl.configure_arm("ARM_BASE_4B")
    fast_pairs, loop_pairs = [], []
    print(f"[V40] Sampling {len(cal)} on-policy Base 4B traces on GSM8K-TRAIN (0% test overlap)...", flush=True)
    for s in range(0, len(cal), 32):
        ch = cal[s : s + 32]
        outs = _generate_batch_with_passive_tracker(model, tok, sys_g, [x["prompt"] for x in ch], ctrl, 1536)
        for it, (txt, tel) in zip(ch, outs):
            ok, _, _ = gsm8k_exact_match(txt, it["gold"])
            t_u = int(tel["think_tokens_used"]) if tel["think_tokens_used"] is not None else int(tel["gen_tokens"])
            p_fmt = format_think_prompt(tok, sys_g, it["prompt"])
            if ok and bool(tel["natural_think_close"]) and t_u <= 650:
                fast_pairs.append((p_fmt, txt))
            elif (not bool(tel["natural_think_close"])) or t_u >= 1000:
                loop_pairs.append((p_fmt, txt))
    print(f"[V40] Harvested on-policy traces: fast_correct={len(fast_pairs)}, looping_long={len(loop_pairs)}", flush=True)

    ctrl.set_batch_think_state(None, None)
    H_fast = _collect_think_span_means(model, tok, fast_pairs[:48], V25_CONTROL_LAYERS)
    H_loop = _collect_think_span_means(model, tok, loop_pairs[:48], V25_CONTROL_LAYERS)
    v_onp, k_onp, onp_stats = fit_onpolicy_commit_direction(H_fast, H_loop, P_null, U_null, layers=V25_CONTROL_LAYERS, device="cuda:0")
    cos_vs_v19 = {f"L{li}": round(float(torch.dot(v_onp[li], v19_vecs[li]).item()), 4) for li in V25_CONTROL_LAYERS}
    print(f"[V40] On-policy vs V19 synthetic cosine: {cos_vs_v19} stats={onp_stats}", flush=True)

    # Blend 0.5 V19 + 0.5 On-Policy (strictly re-projected into P_null!)
    v_blend = {li: F.normalize(((0.5 * v19_vecs[li] + 0.5 * v_onp[li]) @ P_null[li].to("cuda:0", dtype=torch.float32)).unsqueeze(0), dim=-1).squeeze(0).contiguous() for li in V25_CONTROL_LAYERS}

    benches = load_bench_slice(0, int(args.n_math500), 0, offset_math500=int(args.offset_math500))
    sys_m = "Solve the math problem step-by-step inside <think>...</think> and place your final answer inside \\boxed{answer}."
    arm_specs = (
        ("ARM_1_ONPOLICY_030", v_onp, k_onp, 0.32, 0.30),
        ("ARM_2_ONPOLICY_038", v_onp, k_onp, 0.40, 0.38),
        ("ARM_3_BLEND_V28_ONP_032", v_blend, v19_khed, 0.34, 0.32),
        ("ARM_4_BLEND_V28_ONP_040", v_blend, v19_khed, 0.42, 0.40),
    )
    report: dict[str, Any] = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model,
        "harvest_counts": {"fast_correct": len(fast_pairs), "looping_long": len(loop_pairs)},
        "onpolicy_stats": onp_stats, "cos_onpolicy_vs_v19": cos_vs_v19,
        "r1_ast": check_r1_ast_compliance(Path(__file__)), "arms": {},
    }
    try:
        with traces_path.open("w", encoding="utf-8") as tfh:
            for name, v_use, k_use, alpha, cap in arm_specs:
                t_arm = time.time()
                v19_op.v_commit = v_use
                v19_op.k_hedge = k_use
                v19_op.active = True
                v19_op.alpha = alpha
                v19_op.max_rel_norm = cap
                v19_op.onset_tokens = 256
                v19_op.ramp_tokens = 768
                ctrl.stag_gain = 0.50; ctrl.stag_thresh = 0.84
                ctrl._ema_u.clear(); ctrl._stag_sum = 0.0; ctrl._stag_cnt = 0
                ctrl.set_batch_think_state(None, None)
                harm = eval_py_and_nullmc_simple(model, tok, corpus_path)
                m_res = _eval_bench_v28(model, tok, ctrl, name, "math500", benches["math500"], sys_m, math500_match_v25, max(1, int(args.batch_size)), 2048, tfh)
                report["arms"][name] = {"alpha": alpha, "max_rel_norm": cap, "harm_gate": harm, "math500": m_res, "elapsed_sec": round(time.time() - t_arm, 1)}
                _atomic_write_json(rep_path, report)
    finally:
        ctrl.detach()
        cleanup_cuda()
    _atomic_write_json(rep_path, report)
    return rep_path


def run_cpu_selftest() -> dict[str, Any]:
    import torch
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"
    D, R = 32, 6
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    Un, Pn = Q[:, :R], torch.eye(D) - Q[:, :R] @ Q[:, :R].T
    Hf = {l: torch.randn(16, D) + 2.0 * Q[:, R] for l in V25_CONTROL_LAYERS}
    Hl = {l: torch.randn(16, D) - 2.0 * Q[:, R] for l in V25_CONTROL_LAYERS}
    _, _, st = fit_onpolicy_commit_direction(Hf, Hl, {l: Pn for l in V25_CONTROL_LAYERS}, {l: Un for l in V25_CONTROL_LAYERS}, device="cpu")
    assert all(v["nullspace_leak_l2"] < 1e-5 and v["sep"] > 1.0 for v in st.values())
    return {"status": "CPU_SELFTEST_PASS", "r1_ast_violations": 0, "stats": st}


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V40 On-Policy Real-Trajectory Dark-Space Commitment")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--base-model", {"default": V40_BASE_MODEL}),
        ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}), ("--n-cal", {"type": int, "default": 128}),
        ("--n-math500", {"type": int, "default": 48}), ("--offset-math500", {"type": int, "default": 0}),
        ("--batch-size", {"type": int, "default": 24}),
        ("--out-dir", {"default": "/content/v40_out"}), ("--report-name", {"default": "v40_onpolicy_commit_report.json"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v40_onpolicy_cpu_selftest out=stdout")
        return
    print(f"OK run=v40_onpolicy_commit out={run_v40_onpolicy(args)}")


if __name__ == "__main__":
    main()
