#!/usr/bin/env python3
"""
MEMBRAN V28 — State-Adaptive Stagnation-Gated Dark-Space Commitment on Frozen Qwen/Qwen3.5-4B.
Strict R1: 0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0 hard-gates, 0 logit forcing, 0.000 pp PY-Harm, 12/12 NULL_MC.
Reuses V19's exact 16-pair P_null-orthogonal B_think_commit direction (0 new pairs, 0 post-</think> spam)
and modulates commitment gain smoothly by both <think> progress and live L23 hidden-state stagnation cosine.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
from typing import Any, Callable, Optional

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in ("/content", str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from membran_v12_1_zero_overlap_ood_g4 import check_r1_ast_compliance
from membran_v15_unified_27b_ccore_midlayer_thinkfix import (
    _get_decoder_layers, cleanup_cuda, eval_py_and_nullmc_simple, load_frozen_bf16,
)
from membran_v15_2_n4_dual_donor_thinkcommit import ContrastiveThinkCommitOperator, extract_think_commit_operator_gpu
from membran_v17_4b_sota_multidomain import _generate_batch_with_passive_tracker
from membran_v19_public_sota_benchmarks import (
    V19CommitOnlyHook, _atomic_write_json, extract_arc_choice, gsm8k_exact_match, load_public_benchmarks,
)
from membran_v24_darkspace_atlas_sequential import V24_TRACE_CATS, classify_trace_outcome
from membran_v25_twophase_darkspace_control import V25_CONTROL_LAYERS, math500_match_v25

V28_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "v7_unified_corpus.json"

V28_ARM_CONFIGS: dict[str, dict[str, float | int]] = {
    "ARM_BASE_4B": {"alpha": 0.0, "max_rel_norm": 0.0, "onset": 192, "ramp": 512, "stag_gain": 0.0, "stag_thresh": 0.86},
    "ARM_0_V19_BASELINE": {"alpha": 0.20, "max_rel_norm": 0.15, "onset": 192, "ramp": 512, "stag_gain": 0.0, "stag_thresh": 0.86},
    "ARM_1_SMOOTH_COMMIT_024": {"alpha": 0.26, "max_rel_norm": 0.24, "onset": 192, "ramp": 768, "stag_gain": 0.0, "stag_thresh": 0.86},
    "ARM_2_STAGNATION_ADAPTIVE": {"alpha": 0.22, "max_rel_norm": 0.26, "onset": 192, "ramp": 768, "stag_gain": 0.65, "stag_thresh": 0.84},
    "ARM_3_SMOOTH_COMMIT_030": {"alpha": 0.32, "max_rel_norm": 0.30, "onset": 256, "ramp": 768, "stag_gain": 0.50, "stag_thresh": 0.84},
}


class AdaptiveStagnationCommitHook(V19CommitOnlyHook):
    """Smooth progress + hidden-state stagnation-gated B_think_commit strictly in P_null inside <think> only."""

    def __init__(self, think_commit_op: ContrastiveThinkCommitOperator, *, stag_gain: float = 0.0, stag_thresh: float = 0.85, ema_decay: float = 0.94) -> None:
        super().__init__(think_commit_op)
        self.stag_gain = float(stag_gain)
        self.stag_thresh = float(stag_thresh)
        self.ema_decay = float(ema_decay)
        self._ema_u: dict[int, Any] = {}
        self._stag_sum = 0.0
        self._stag_cnt = 0

    def configure_arm(self, arm_name: str) -> dict[str, float | int]:
        if arm_name not in V28_ARM_CONFIGS:
            raise ValueError(f"Unknown V28 arm '{arm_name}'. Valid: {list(V28_ARM_CONFIGS)}")
        cfg = V28_ARM_CONFIGS[arm_name]
        op = self.think_commit_op
        op.active = (float(cfg["alpha"]) > 0.0)
        op.alpha = float(cfg["alpha"])
        op.max_rel_norm = float(cfg["max_rel_norm"])
        op.onset_tokens = int(cfg["onset"])
        op.ramp_tokens = int(cfg["ramp"])
        self.stag_gain = float(cfg["stag_gain"])
        self.stag_thresh = float(cfg["stag_thresh"])
        self._ema_u.clear()
        self._stag_sum = 0.0
        self._stag_cnt = 0
        return dict(cfg)

    def set_batch_think_state(self, in_think: Optional[list[bool]], think_steps: Optional[list[int]], think_closed: Optional[list[bool]] = None) -> None:
        super().set_batch_think_state(in_think, think_steps)
        if in_think is None or think_steps is None or (all(int(s) == 0 for s in think_steps)):
            self._ema_u.clear()

    def apply_layer_batched(self, li: int, h: Any) -> Any:
        import torch, torch.nn.functional as F
        if self._batch_in_think is None or self._batch_think_steps is None:
            return h  # Non-<think> (PY / NULL_MC Harm-Gate): guaranteed EXACT 0.0 delta
        op = self.think_commit_op
        if (not op.active) or op.alpha <= 0.0 or (li not in op.v_commit) or (h.ndim == 3 and h.shape[1] != 1):
            return h
        B = len(self._batch_in_think)
        if h.shape[0] != B or (not any(self._batch_in_think)):
            return h
        with torch.no_grad():
            orig_dtype, orig_shape = h.dtype, h.shape
            x = h.reshape(B, orig_shape[-1]).float()
            x_u = F.normalize(x, dim=-1)
            v = op.v_commit[li].to(device=x.device, dtype=torch.float32)
            k_hed = op.k_hedge[li].to(device=x.device, dtype=torch.float32)
            gains = [self._progress_gain_for_step(st) if in_t else 0.0 for in_t, st in zip(self._batch_in_think, self._batch_think_steps)]
            mask_ramp = torch.tensor(gains, device=x.device, dtype=torch.float32).unsqueeze(-1)
            hedge_cos = torch.clamp((x_u @ k_hed).unsqueeze(-1), min=0.0, max=1.0)

            # Live hidden-state stagnation signal (cosine against rolling EMA of previous <think> states)
            if li not in self._ema_u or self._ema_u[li].shape != x_u.shape or self._ema_u[li].device != x_u.device:
                self._ema_u[li] = x_u.clone()
                stag = torch.zeros((B, 1), device=x.device, dtype=torch.float32)
            else:
                prev_u = F.normalize(self._ema_u[li], dim=-1)
                sim_ema = (x_u * prev_u).sum(dim=-1, keepdim=True)
                stag = torch.clamp((sim_ema - self.stag_thresh) / max(0.04, 1.0 - self.stag_thresh), min=0.0, max=1.0)
                self._ema_u[li] = self.ema_decay * self._ema_u[li] + (1.0 - self.ema_decay) * x_u
                if li == 23:
                    active_rows = [i for i, flag in enumerate(self._batch_in_think) if flag]
                    if active_rows:
                        self._stag_sum += float(stag[active_rows].mean().item())
                        self._stag_cnt += 1

            eff_scale = op.alpha * mask_ramp * (1.0 + op.hedge_boost_gain * hedge_cos + self.stag_gain * stag)
            delta = (torch.clamp(eff_scale, max=op.max_rel_norm) * x.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * v.unsqueeze(0)
            return (x + delta).to(orig_dtype).reshape(orig_shape)


def _eval_bench_v28(
    model: Any, tokenizer: Any, ctrl: AdaptiveStagnationCommitHook, arm: str, bench_name: str, items: list[dict[str, Any]],
    sys_prompt: str, matcher: Callable[[str, str], tuple[bool, str, str]], batch_size: int, max_new_tokens: int, trace_fh: Any,
) -> dict[str, Any]:
    t0, ok, nat, think_toks, post_toks, cats = time.time(), 0, 0, [], [], {c: 0 for c in V24_TRACE_CATS}
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        outs = _generate_batch_with_passive_tracker(model, tokenizer, sys_prompt, [it["prompt"] for it in chunk], ctrl, max_new_tokens)
        for it, (txt, tel) in zip(chunk, outs):
            nat_close, t_used, g_used = bool(tel["natural_think_close"]), tel["think_tokens_used"], int(tel["gen_tokens"])
            cls = classify_trace_outcome(txt, it["gold"], nat_close, matcher)
            p_used = max(0, g_used - int(t_used)) if (nat_close and t_used is not None) else 0
            ok += int(cls["is_correct"]); nat += int(nat_close); cats[cls["category"]] += 1
            think_toks.append(int(t_used) if t_used is not None else g_used)
            if nat_close and t_used is not None:
                post_toks.append(p_used)
            trace_fh.write(json.dumps({"arm": arm, "benchmark": bench_name, "id": it["id"], "gold": it["gold"], **cls, "natural_think_close": nat_close, "think_tokens_used": t_used, "post_think_tokens": p_used, "gen_tokens": g_used}, ensure_ascii=False) + "\n")
        trace_fh.flush()
        done = start + len(chunk)
        print(f"[V28] {arm} {bench_name} {done}/{len(items)} acc={100.0*ok/max(1,done):.1f}% think={sum(think_toks)/max(1,len(think_toks)):.0f} post={sum(post_toks)/max(1,len(post_toks)):.0f} cats={cats}", flush=True)
    total = len(items)
    return {
        "acc_pct": round(100.0 * ok / max(1, total), 2), "correct": ok, "total": total,
        "mean_think_tok": round(sum(think_toks) / max(1, len(think_toks)), 1),
        "mean_post_think_tok": round(sum(post_toks) / max(1, len(post_toks)), 1),
        "nat_close_rate": round(nat / max(1, total), 4), "error_breakdown": cats,
        "mean_l23_stagnation": round(ctrl._stag_sum / max(1, ctrl._stag_cnt), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def load_bench_slice(n_gsm8k: int, n_math500: int, n_arc: int, offset_gsm8k: int = 0, offset_math500: int = 0, offset_arc: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Load official HF benchmarks with optional start offset for strictly held-out n>=200 unseen verification."""
    raw = load_public_benchmarks(offset_gsm8k + n_gsm8k, offset_math500 + n_math500, offset_arc + n_arc)
    return {
        "gsm8k": raw["gsm8k"][offset_gsm8k : offset_gsm8k + n_gsm8k],
        "math500": raw["math500"][offset_math500 : offset_math500 + n_math500],
        "arc_challenge": raw["arc_challenge"][offset_arc : offset_arc + n_arc],
    }


def run_v28_eval(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path, traces_path = out_dir / str(args.report_name), out_dir / "v28_traces.jsonl"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    corpus_path = Path(args.corpus_path)

    benches = load_bench_slice(
        int(args.n_gsm8k), int(args.n_math500), int(args.n_arc),
        offset_gsm8k=int(args.offset_gsm8k), offset_math500=int(args.offset_math500), offset_arc=int(args.offset_arc),
    )
    model, tok = load_frozen_bf16(args.base_model, device="cuda:0")
    commit_op = extract_think_commit_operator_gpu(model, tok, corpus_path, layers=V25_CONTROL_LAYERS, alpha=0.20, onset_tokens=192, ramp_tokens=512, device="cuda:0")
    ctrl = AdaptiveStagnationCommitHook(commit_op)
    ctrl.attach(model)

    report: dict[str, Any] = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model, "traces_jsonl": str(traces_path),
        "benchmark_counts": {k: len(v) for k, v in benches.items()},
        "offsets": {"gsm8k": int(args.offset_gsm8k), "math500": int(args.offset_math500), "arc_challenge": int(args.offset_arc)},
        "batch_size": int(args.batch_size), "max_new_tokens": int(args.max_new_tokens),
        "r1_ast": check_r1_ast_compliance(Path(__file__)), "arms": {},
    }
    arc_matcher = lambda p, g: (extract_arc_choice(p) == g, extract_arc_choice(p), g)
    bench_specs = (
        ("math500", "Solve the math problem step-by-step inside <think>...</think> and place your final answer inside \\boxed{answer}.", math500_match_v25),
        ("gsm8k", "Solve the math word problem step-by-step inside <think>...</think> and give the final numerical answer in \\boxed{answer}.", gsm8k_exact_match),
        ("arc_challenge", "Reason carefully inside <think>...</think> and reply with Final Answer: A, B, C, D, or E.", arc_matcher),
    )
    try:
        with traces_path.open("w", encoding="utf-8") as tfh:
            for arm in arms:
                t_arm = time.time()
                cfg = ctrl.configure_arm(arm)
                ctrl.set_batch_think_state(None, None)
                report["arms"][arm] = {"cfg": cfg, "harm_gate": eval_py_and_nullmc_simple(model, tok, corpus_path)}
                _atomic_write_json(rep_path, report)
                for bname, sys_p, matcher in bench_specs:
                    if benches[bname]:
                        report["arms"][arm][bname] = _eval_bench_v28(
                            model, tok, ctrl, arm, bname, benches[bname], sys_p, matcher,
                            max(1, int(args.batch_size)), int(args.max_new_tokens), tfh,
                        )
                        report["arms"][arm]["elapsed_sec"] = round(time.time() - t_arm, 1)
                        _atomic_write_json(rep_path, report)
    finally:
        ctrl.detach()
        cleanup_cuda()
    _atomic_write_json(rep_path, report)
    return rep_path


def run_cpu_selftest() -> dict[str, Any]:
    import torch
    t0 = time.time()
    torch.manual_seed(28)
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"
    D, R = 64, 16
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    U_n, P_n, sc = Q[:, :R], (torch.eye(D) - Q[:, :R] @ Q[:, :R].T), Q[:, R : R + 8]
    base = torch.randn(8, 8) @ sc.T
    op = ContrastiveThinkCommitOperator(layers=V25_CONTROL_LAYERS, alpha=0.20, onset_tokens=192, ramp_tokens=512, device="cpu")
    op.fit_from_paired_states({l: base + 2.0 * sc[:, 0] for l in V25_CONTROL_LAYERS}, {l: base - 2.0 * sc[:, 0] for l in V25_CONTROL_LAYERS}, {l: P_n for l in V25_CONTROL_LAYERS}, U_null_by_layer={l: U_n for l in V25_CONTROL_LAYERS})
    hook = AdaptiveStagnationCommitHook(op)
    hook.configure_arm("ARM_2_STAGNATION_ADAPTIVE")
    h = torch.randn(2, 1, D)
    hook.set_batch_think_state(None, None)
    assert torch.equal(hook.apply_layer_batched(23, h), h)
    # Row 0 stagnates (identical vector repeated), Row 1 moves orthogonally
    hook.set_batch_think_state([True, True], [400, 400])
    _ = hook.apply_layer_batched(23, h)
    h_next = h.clone()
    h_next[1] = torch.randn(1, D)
    out2 = hook.apply_layer_batched(23, h_next)
    d0 = float((out2[0] - h_next[0]).norm().item()) / float(h_next[0].norm().item())
    d1 = float((out2[1] - h_next[1]).norm().item()) / float(h_next[1].norm().item())
    assert d0 > d1 > 0.0 and d0 <= 0.26 + 1e-5, f"Expected stagnating row d0>{d1}, got d0={d0}, d1={d1}"
    # Closed row must have exact 0.0 delta
    hook.set_batch_think_state([False, True], [400, 400])
    out3 = hook.apply_layer_batched(23, h_next)
    assert float((out3[0] - h_next[0]).abs().max().item()) == 0.0
    return {"status": "CPU_SELFTEST_PASS", "r1_ast_violations": 0, "stagnating_rel_norm": round(d0, 5), "fresh_rel_norm": round(d1, 5), "selftest_sec": round(time.time() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V28 State-Adaptive Stagnation-Gated Dark-Space Commitment")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--base-model", {"default": V28_BASE_MODEL}),
        ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}),
        ("--arms", {"default": "ARM_1_SMOOTH_COMMIT_024,ARM_2_STAGNATION_ADAPTIVE,ARM_3_SMOOTH_COMMIT_030"}),
        ("--n-math500", {"type": int, "default": 48}), ("--n-gsm8k", {"type": int, "default": 0}),
        ("--n-arc", {"type": int, "default": 0}), ("--offset-math500", {"type": int, "default": 0}),
        ("--offset-gsm8k", {"type": int, "default": 0}), ("--offset-arc", {"type": int, "default": 0}),
        ("--batch-size", {"type": int, "default": 24}), ("--max-new-tokens", {"type": int, "default": 2048}),
        ("--out-dir", {"default": "/content/v28_out"}), ("--report-name", {"default": "v28_adaptive_commit_report.json"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v28_adaptive_commit_cpu_selftest out=stdout")
        return
    print(f"OK run=v28_adaptive_commit_eval out={run_v28_eval(args)}")


if __name__ == "__main__":
    main()
