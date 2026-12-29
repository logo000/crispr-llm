#!/usr/bin/env python3
"""
MEMBRAN V25 — Pure Model-Side Two-Phase Dark-Space Control on Frozen Qwen/Qwen3.5-4B.
Strict R1: 0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0 hard-gates, 0 retry loops, 0.000 pp PY-Harm.
Phase 1 (inside <think>): B_think_commit + B_antiloop_pivot on L15/19/23/27 (P_null-projected).
Phase 2 (after </think>, think_closed=True): B_concise_answer on L15/19/23/27 (P_null-projected).
"""
from __future__ import annotations

import argparse, json, os, re, sys, tempfile, time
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
from membran_v14_ccore_forensics_and_think_sidechain import assert_zero_banned_leak, format_think_prompt
from membran_v15_unified_27b_ccore_midlayer_thinkfix import _get_decoder_layers, cleanup_cuda, eval_py_and_nullmc_simple, load_frozen_bf16
from membran_v15_2_n4_dual_donor_thinkcommit import ContrastiveThinkCommitOperator, _collect_nullspace_for_layers, extract_think_commit_operator_gpu
from membran_v17_4b_sota_multidomain import BatchedThinkStateTrackerLogitsProcessor, _generate_batch_with_passive_tracker, extract_math_answer, strip_think_block
from membran_v19_public_sota_benchmarks import (
    V19CommitOnlyHook, _atomic_write_json, _to_fraction_or_none, compute_overall_delta_vs_base,
    extract_arc_choice, extract_last_boxed, gsm8k_exact_match, load_public_benchmarks, math500_match, normalize_math500_expr,
)
from membran_v24_darkspace_atlas_sequential import V24_TRACE_CATS, classify_trace_outcome

V25_BASE_MODEL = "Qwen/Qwen3.5-4B"
V25_CONTROL_LAYERS: tuple[int, ...] = (15, 19, 23, 27)
V25_ALL_ARMS: tuple[str, ...] = ("ARM_0_BASE_4B", "ARM_1_V19_COMMIT_ONLY", "ARM_2_V25_TWOPHASE_DARKSPACE")
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "v7_unified_corpus.json"

# --- 1. Neutral Zero-Overlap Contrastive Pairs (12 Anti-Loop Pivot + 16 Concise Answer) ---
# Tuple schema: (prompt, positive_completion, negative_completion) — 0% overlap with MATH-500/GSM8K/ARC.

ANTILOOP_PIVOT_PAIRS_12: tuple[tuple[str, str, str], ...] = (
    ("Closed form of a_{k+1}=3a_k-2, a_0=4.", "<think>Brute-forcing a_5, a_6 wastes steps. Pivot: let b_k=a_k-1, then b_{k+1}=3b_k so a_k=3^{k+1}+1.</think>", "<think>Let's compute a_1=10, a_2=28, a_3=82, a_4=244, a_5=730, a_6=2188, a_7=6562, keep computing a_8, a_9, a_10..."),
    ("Solve u^4-5u^2+4=0 for real u.", "<think>Dividing by u^3 fails. Pivot to w=u^2: (w-1)(w-4)=0 gives u in {-2,-1,1,2}.</think>", "<think>Divide by u^3 is not valid. Wait, divide by u^3 is not valid. Let's try dividing by u^3 again, no divide by u^3 is not valid..."),
    ("Remainder of 7^80 mod 5.", "<think>Listing powers is slow. Pivot to Fermat: 7^4=1 (mod 5), 80=4*20, so 7^80=1 (mod 5).</think>", "<think>7^1=2, 7^2=4, 7^3=3, 7^4=1, 7^5=2, 7^6=4, 7^7=3, 7^8=1, 7^9=2, 7^10=4, let's check 7^11, 7^12, 7^13..."),
    ("Sum_{j=1}^{50} (1/j - 1/(j+1)).", "<think>Adding 50 fractions directly is slow. Pivot to telescoping cancellation: 1 - 1/51 = 50/51.</think>", "<think>j=1 gives 1/2, plus j=2 gives 2/3, plus j=3 gives 3/4, plus j=4 gives 4/5, let's compute j=5, j=6, j=7..."),
    ("Minimum of q(t)=t^2-14t+58.", "<think>Testing integers is inefficient. Pivot to completing the square: (t-7)^2+9 >= 9 at t=7.</think>", "<think>Try t=0:58, t=1:45, t=2:34, t=3:25, t=4:18, t=5:13, wait recheck t=4:18, t=5:13, t=6:10, recheck again..."),
    ("Count even-sized subsets of a 9-set.", "<think>Summing C(9,2k) term-by-term is redundant. Pivot to (1+1)^9 and (1-1)^9: 2^8 = 256.</think>", "<think>C(9,0)=1, C(9,2)=36, C(9,4)=126, wait is C(9,4)=126? Let me recheck C(9,2)=36, C(9,4)=126, C(9,6)=84..."),
    ("Det of 3x3 upper triangular diag (4,-3,5).", "<think>Cofactor expansion is unnecessary. Pivot to triangular property: 4*(-3)*5 = -60.</think>", "<think>Expand row 1, then row 2, wait check cofactor signs again, plus minus plus, wait minus plus minus, re-expand..."),
    ("Integers m with m^2-n^2=17, n>0.", "<think>Scanning m loops forever. Pivot to factoring (m-n)(m+n)=17 (prime): m-n=1, m+n=17 -> m=9.</think>", "<think>Try m=5:25-17=8. Try m=6:36-17=19. Try m=7:49-17=32. Try m=8:64-17=47. Try m=10,11,12,13..."),
    ("Solve h(z)+2h(1-z)=3z.", "<think>Plugging values won't yield h(z). Pivot to symmetry z->1-z: h(1-z)+2h(z)=3(1-z) -> h(z)=2-3z.</think>", "<think>Plug z=0: h(0)+2h(1)=0. Plug z=1: h(1)+2h(0)=3. Plug z=2: h(2)+2h(-1)=6. Plug z=3, z=4, z=5..."),
    ("Sum of roots of 3p^3-12p^2+7p-5=0.", "<think>Factoring this cubic is a dead end. Pivot to Vieta's formula: -(-12)/3 = 4 immediately.</think>", "<think>Test p=1:-7. Test p=-1:-27. Test p=5:105. Test p=1/3, -1/3, 5/3, -5/3, none work, test again..."),
    ("Compute log_2(128)+log_2(1/8).", "<think>Decimal logs are messy. Pivot to log product rule: log_2(128/8)=log_2(16)=4.</think>", "<think>ln(128)/ln(2) is ~4.852/0.693, wait recalculate 4.852/0.693, maybe 7.001, re-approximate..."),
    ("Slope perpendicular to 4x+5y=11.", "<think>Listing points is wasted work. Pivot to slope-intercept: slope -4/5 -> perpendicular slope 5/4.</think>", "<think>When x=0, y=11/5. When x=1, y=7/5. When x=2, y=3/5. When x=3, y=-1/5. Let's check x=4, x=5..."),
)

CONCISE_ANSWER_PAIRS_16: tuple[tuple[str, str, str], ...] = (
    ("Compute 17 * 6.", "<think>17*6=102.</think>\n\\boxed{102}", "<think>17*6=102.</think>\nLet us break down 17*6 step by step.\nStep 1: Write 17 as 10+7.\nStep 2: 10*6=60, 7*6=42.\nStep 3: Add 60+42 to get 102."),
    ("Solve 5y - 9 = 21.", "<think>5y=30 -> y=6.</think>\nThe solution is \\boxed{6}.", "<think>5y=30 -> y=6.</think>\nLet us carefully solve 5y-9=21 from Step 1.\nStep 1: Add 9 to both sides -> 5y=30.\nStep 2: Divide by 5 -> y=6.\nStep 3: Substitute back to verify."),
    ("Area of right triangle with legs 8 and 15.", "<think>0.5*8*15=60.</think>\n\\boxed{60}", "<think>0.5*8*15=60.</think>\nRecall the geometric formula for triangle area.\nStep 1: Area = 1/2 * base * height.\nStep 2: Multiply 8*15=120.\nStep 3: Divide by 2 to obtain 60."),
    ("Simplify 18/24.", "<think>gcd(18,24)=6 -> 3/4.</think>\n\\boxed{\\frac{3}{4}}", "<think>gcd(18,24)=6 -> 3/4.</think>\nTo reduce 18/24 we factor both numbers.\nStep 1: 18=2*3*3.\nStep 2: 24=2*2*2*3.\nStep 3: Cancel common factors 2 and 3 to reach 3/4."),
    ("Perimeter of square of area 49.", "<think>side=7, perim=28.</think>\n\\boxed{28}", "<think>side=7, perim=28.</think>\nWe are given a square of area 49.\nStep 1: Area = s^2 so s = sqrt(49) = 7.\nStep 2: A square has four equal sides.\nStep 3: Multiply 4*7 to obtain 28."),
    ("Evaluate 2^5 + 3^2.", "<think>32+9=41.</think>\n\\boxed{41}", "<think>32+9=41.</think>\nLet us evaluate each exponential term separately.\nStep 1: 2^5 = 2*2*2*2*2 = 32.\nStep 2: 3^2 = 3*3 = 9.\nStep 3: Sum 32+9 to obtain 41."),
    ("Mean of {4, 10, 13, 17}.", "<think>44/4=11.</think>\n\\boxed{11}", "<think>44/4=11.</think>\nTo find the arithmetic mean we follow the definition.\nStep 1: Sum 4+10+13+17 = 44.\nStep 2: Count the items (4).\nStep 3: Divide 44 by 4 to get 11."),
    ("Convert 3/5 to percent.", "<think>0.6 = 60%.</think>\n\\boxed{60\\%}", "<think>0.6 = 60%.</think>\nConverting a fraction to a percentage requires multiplying by 100.\nStep 1: 3/5 = 0.6.\nStep 2: 0.6*100 = 60.\nStep 3: Append percent sign for 60%."),
    ("Hypotenuse of legs 5 and 12.", "<think>sqrt(25+144)=13.</think>\n\\boxed{13}", "<think>sqrt(25+144)=13.</think>\nBy the Pythagorean theorem c^2 = a^2 + b^2.\nStep 1: 5^2=25 and 12^2=144.\nStep 2: Add 25+144=169.\nStep 3: Take square root to obtain 13."),
    ("Compute gcd(42, 56).", "<think>56-42=14 -> 14.</think>\n\\boxed{14}", "<think>56-42=14 -> 14.</think>\nWe apply the Euclidean algorithm.\nStep 1: Divide 56 by 42, remainder 14.\nStep 2: Divide 42 by 14, remainder 0.\nStep 3: The last nonzero divisor is 14."),
    ("Evaluate |-19 + 7|.", "<think>|-12|=12.</think>\n\\boxed{12}", "<think>|-12|=12.</think>\nFirst simplify inside the absolute value.\nStep 1: -19+7 = -12.\nStep 2: Absolute value measures distance from zero.\nStep 3: Therefore |-12| = 12."),
    ("Cube root of 343.", "<think>7^3=343.</think>\n\\boxed{7}", "<think>7^3=343.</think>\nWe seek x such that x^3 = 343.\nStep 1: Test 5^3=125 and 6^3=216.\nStep 2: Test 7^3 = 49*7 = 343.\nStep 3: Hence the cube root is 7."),
    ("Diagonals of a pentagon.", "<think>5*2/2=5.</think>\n\\boxed{5}", "<think>5*2/2=5.</think>\nFor a convex n-gon each vertex connects to n-3 others.\nStep 1: For n=5, 5*2=10 directed diagonals.\nStep 2: Divide by 2 to avoid double counting -> 5."),
    ("Find 15% of 240.", "<think>0.15*240=36.</think>\n\\boxed{36}", "<think>0.15*240=36.</think>\nLet us calculate 15 percent of 240 by decomposition.\nStep 1: 10% of 240 is 24.\nStep 2: 5% of 240 is 12.\nStep 3: Add 24+12 to obtain 36."),
    ("Solve x/4 + 3 = 11.", "<think>x/4=8 -> x=32.</think>\n\\boxed{32}", "<think>x/4=8 -> x=32.</think>\nLet us isolate x step by step.\nStep 1: Subtract 3 from both sides -> x/4=8.\nStep 2: Multiply both sides by 4 -> x=32."),
    ("Sum of interior angles of a hexagon.", "<think>(6-2)*180=720.</think>\n\\boxed{720}", "<think>(6-2)*180=720.</think>\nA convex n-gon triangulates into n-2 triangles.\nStep 1: For n=6 we get 4 triangles.\nStep 2: Multiply 4 by 180 degrees to get 720 degrees."),
)


# --- 2. Rank-1 P_null-Projected Contrastive Operator (0 Backprop, 4B's Own Space) ---

class Rank1ContrastiveOperator:
    """Closed-form Rank-1 P_null-projected steering operator in frozen 4B's native space (0 Backprop)."""

    def __init__(self, name: str, layers: tuple[int, ...] = V25_CONTROL_LAYERS, *, alpha: float = 0.18, max_rel_norm: float = 0.18, device: str = "cpu") -> None:
        self.name, self.layers = str(name), tuple(int(l) for l in layers)
        self.alpha, self.max_rel_norm, self.device = float(alpha), float(max_rel_norm), str(device)
        self.v_dir: dict[int, Any] = {}
        self.fit_stats: dict[str, Any] = {}
        self.active: bool = False

    def fit_from_paired_states(self, H_pos: dict[int, Any], H_neg: dict[int, Any], P_null: dict[int, Any], U_null: Optional[dict[int, Any]] = None) -> dict[str, Any]:
        import torch, torch.nn.functional as F
        stats: dict[str, Any] = {}
        with torch.no_grad():
            for li in self.layers:
                Hp, Hn, Pn = H_pos[li].float().to(self.device), H_neg[li].float().to(self.device), P_null[li].float().to(self.device)
                v = F.normalize((((Hp - Hn).mean(dim=0) @ Pn) @ Pn).unsqueeze(0), dim=-1).squeeze(0).contiguous()
                leak = float((v @ U_null[li].float().to(self.device)).norm().item()) if (U_null and li in U_null) else float((v - v @ Pn).norm().item())
                self.v_dir[li] = v
                stats[f"L{li}"] = {"n_pairs": int(Hp.shape[0]), "sep": round(float(((Hp - Hn) @ v).mean().item()), 5), "nullspace_leak_l2": round(leak, 9)}
        self.fit_stats = stats
        return stats

    def apply_batched(self, li: int, h: Any, row_gains: list[float]) -> Any:
        import torch
        if (not self.active) or self.alpha <= 0.0 or (li not in self.v_dir) or (h.ndim == 3 and h.shape[1] != 1):
            return h
        B = len(row_gains)
        if h.shape[0] != B or (not any(g > 0.0 for g in row_gains)):
            return h
        with torch.no_grad():
            dt, sh = h.dtype, h.shape
            x = h.reshape(B, sh[-1]).float()
            v = self.v_dir[li].to(device=x.device, dtype=torch.float32)
            gains = torch.tensor(row_gains, device=x.device, dtype=torch.float32).unsqueeze(-1)
            mag = torch.clamp(self.alpha * gains, max=self.max_rel_norm) * x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return (x + mag * v.unsqueeze(0)).to(dt).reshape(sh)


def extract_rank1_operator_gpu(
    model: Any, tokenizer: Any, pairs: tuple[tuple[str, str, str], ...], *, name: str,
    P_null: dict[int, Any], U_null: dict[int, Any], layers: tuple[int, ...] = V25_CONTROL_LAYERS,
    alpha: float = 0.18, max_rel_norm: float = 0.18, post_think_only: bool = False, device: str = "cuda:0",
) -> Rank1ContrastiveOperator:
    """Forward-only (0 Backprop) extraction of a Rank-1 P_null operator from neutral (prompt, pos, neg) tuples."""
    import torch
    assert_zero_banned_leak([" ".join(p) for p in pairs], context=f"v25_{name}")
    sys_p = "Solve the math problem step-by-step inside <think>...</think> and place your final answer inside \\boxed{answer}."
    layers_mod, first_dev, buf = _get_decoder_layers(model), next(model.parameters()).device, {}
    handles = [layers_mod[li].register_forward_hook(lambda _m, _i, o, li=li: (buf.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach()), o)[1]) for li in layers]
    h_pos, h_neg = {li: [] for li in layers}, {li: [] for li in layers}
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    close_id = int(close_ids[-1]) if close_ids else 151668
    try:
        with torch.no_grad():
            for prompt, pos_txt, neg_txt in pairs:
                p_ids = tokenizer(format_think_prompt(tokenizer, sys_p, prompt), add_special_tokens=False)["input_ids"]
                for txt, dst in ((pos_txt, h_pos), (neg_txt, h_neg)):
                    c_ids = tokenizer(txt, add_special_tokens=False)["input_ids"][:256]
                    buf.clear()
                    inp = torch.tensor([(p_ids + c_ids)[:768]], dtype=torch.long, device=first_dev)
                    model(input_ids=inp, use_cache=False, logits_to_keep=1)
                    st = min(len(p_ids) + c_ids.index(close_id) + 1, inp.shape[1] - 1) if (post_think_only and close_id in c_ids) else min(len(p_ids), inp.shape[1] - 1)
                    for li in layers:
                        dst[li].append(buf[li][0, st:, :].float().mean(dim=0).cpu())
    finally:
        for h in handles:
            h.remove()
    op = Rank1ContrastiveOperator(name, layers=layers, alpha=alpha, max_rel_norm=max_rel_norm, device=device)
    op.fit_from_paired_states({li: torch.stack(h_pos[li], 0) for li in layers}, {li: torch.stack(h_neg[li], 0) for li in layers}, P_null, U_null)
    return op


# --- 3. Two-Phase Batched Controller (Phase 1 in <think>, Phase 2 after </think>, 0.0 on non-<think>) ---

class V25TwoPhaseController(V19CommitOnlyHook):
    """Phase 1 (in_think): B_think_commit + B_antiloop_pivot. Phase 2 (not in_think & think_closed): B_concise_answer."""

    def __init__(self, think_commit_op: ContrastiveThinkCommitOperator, antiloop_op: Rank1ContrastiveOperator, concise_op: Rank1ContrastiveOperator) -> None:
        super().__init__(think_commit_op)
        self.antiloop_op, self.concise_op = antiloop_op, concise_op
        self._batch_think_closed: Optional[list[bool]] = None

    def set_batch_think_state(self, in_think: Optional[list[bool]], think_steps: Optional[list[int]], think_closed: Optional[list[bool]] = None) -> None:
        super().set_batch_think_state(in_think, think_steps)
        if in_think is None or think_steps is None:
            self._batch_think_closed = None
        elif think_closed is not None:
            self._batch_think_closed = [bool(c) for c in think_closed]
        else:
            self._batch_think_closed = [(not bool(it)) and (int(st) > 0) for it, st in zip(in_think, think_steps)]

    def configure_arm(self, arm: str) -> None:
        if arm not in V25_ALL_ARMS:
            raise ValueError(f"Unsupported V25 arm '{arm}'. Valid: {V25_ALL_ARMS}")
        self.think_commit_op.active = (arm != "ARM_0_BASE_4B")
        self.antiloop_op.active = (arm == "ARM_2_V25_TWOPHASE_DARKSPACE")
        self.concise_op.active = (arm == "ARM_2_V25_TWOPHASE_DARKSPACE")

    def _antiloop_gain(self, think_step: int) -> float:
        op = self.think_commit_op
        return 0.0 if think_step < op.onset_tokens else float(min(1.0, 0.25 + 0.75 * float(think_step - op.onset_tokens) / float(max(1, op.ramp_tokens))))

    def apply_layer_batched(self, li: int, h: Any) -> Any:
        if self._batch_in_think is None or self._batch_think_steps is None or self._batch_think_closed is None:
            return h  # Non-<think> sequences (PY / NULL_MC Harm-Gate): guaranteed exact 0.0 delta
        h = super().apply_layer_batched(li, h)
        if self.antiloop_op.active:
            h = self.antiloop_op.apply_batched(li, h, [self._antiloop_gain(st) if in_t else 0.0 for in_t, st in zip(self._batch_in_think, self._batch_think_steps)])
        if self.concise_op.active:
            h = self.concise_op.apply_batched(li, h, [1.0 if ((not in_t) and closed) else 0.0 for in_t, closed in zip(self._batch_in_think, self._batch_think_closed)])
        return h

    def attach(self, model: Any) -> None:
        self.detach()
        layers_mod = _get_decoder_layers(model)
        for li in sorted(set(self.think_commit_op.layers) | set(self.antiloop_op.layers) | set(self.concise_op.layers)):
            def _mk(layer_i: int):
                def _hook(_m: Any, _i: Any, out: Any) -> Any:
                    h = self.apply_layer_batched(layer_i, out[0] if isinstance(out, tuple) else out)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _hook
            self._handles.append(layers_mod[li].register_forward_hook(_mk(li)))


# --- 4. Fair Standard MATH-500 Grader (math500_match_v25) for ALL Arms ---

def normalize_math500_v25(expr: str) -> str:
    """Extends v19.normalize_math500_expr with standard LaTeX shorthand normalization (\\sqrt2, \\frac12)."""
    s = str(expr).strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac(\{[^{}]+\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    return normalize_math500_expr(s)

def _strip_eq_var_prefix(norm_expr: str) -> str:
    m = re.fullmatch(r"[a-z](?:_[a-z0-9]+)?=(.+)", norm_expr)
    return m.group(1) if m else norm_expr

def math500_match_v25(pred_text: str, gold_answer: str) -> tuple[bool, str, str]:
    """Fair standard MATH-500 grader applied identically to Base 4B, V19 Commit-Only, and V25."""
    ok_v19, p19, g19 = math500_match(pred_text, gold_answer)
    if ok_v19:
        return True, p19, g19
    body = strip_think_block(pred_text)
    pred_raw = extract_last_boxed(body)
    pred_norm = normalize_math500_v25(pred_raw if pred_raw is not None else extract_math_answer(pred_text))
    gold_boxed = extract_last_boxed(str(gold_answer))
    gold_norm = normalize_math500_v25(gold_boxed if gold_boxed is not None else str(gold_answer))
    if not pred_norm or not gold_norm:
        return False, pred_norm, gold_norm
    p_cand, g_cand = _strip_eq_var_prefix(pred_norm), _strip_eq_var_prefix(gold_norm)
    if pred_norm == gold_norm or p_cand == g_cand:
        return True, pred_norm, gold_norm
    fp, fg = _to_fraction_or_none(p_cand), _to_fraction_or_none(g_cand)
    if fp is not None and fg is not None:
        return (fp == fg), pred_norm, gold_norm
    try:
        import sympy as sp  # type: ignore
        if sp.simplify(sp.sympify(p_cand) - sp.sympify(g_cand)) == 0:
            return True, pred_norm, gold_norm
    except Exception:
        pass
    return False, pred_norm, gold_norm


# --- 5. 3-Arm Public SOTA Evaluation + Full Trace Logging ---

def _eval_benchmark_v25(
    model: Any, tokenizer: Any, ctrl: V25TwoPhaseController, arm: str, bench_name: str, items: list[dict[str, Any]],
    sys_prompt: str, detail_matcher: Callable[[str, str], tuple[bool, str, str]], batch_size: int, max_new_tokens: int, trace_fh: Any,
) -> dict[str, Any]:
    t0, ok, nat, think_toks, post_toks, cats = time.time(), 0, 0, [], [], {c: 0 for c in V24_TRACE_CATS}
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        outs = _generate_batch_with_passive_tracker(model, tokenizer, sys_prompt, [it["prompt"] for it in chunk], ctrl, max_new_tokens)
        for it, (txt, tel) in zip(chunk, outs):
            nat_close, t_used, g_used = bool(tel["natural_think_close"]), tel["think_tokens_used"], int(tel["gen_tokens"])
            cls = classify_trace_outcome(txt, it["gold"], nat_close, detail_matcher)
            p_used = max(0, g_used - int(t_used)) if (nat_close and t_used is not None) else 0
            ok += int(cls["is_correct"]); nat += int(nat_close); cats[cls["category"]] += 1
            think_toks.append(int(t_used) if t_used is not None else g_used)
            if nat_close and t_used is not None:
                post_toks.append(p_used)
            trace_fh.write(json.dumps({"arm": arm, "benchmark": bench_name, "id": it["id"], "prompt": it["prompt"], "gold": it["gold"], **cls, "natural_think_close": nat_close, "think_tokens_used": t_used, "post_think_tokens": p_used, "gen_tokens": g_used, "raw_output": txt}, ensure_ascii=False) + "\n")
        trace_fh.flush()
        done = start + len(chunk)
        print(f"[V25] {arm} {bench_name} {done}/{len(items)} acc={100.0 * ok / max(1, done):.1f}% post_tok={sum(post_toks) / max(1, len(post_toks)):.1f} cats={cats}", flush=True)
    total = len(items)
    return {
        "acc_pct": round(100.0 * ok / max(1, total), 2), "correct": ok, "total": total,
        "mean_think_tok": round(sum(think_toks) / max(1, len(think_toks)), 1),
        "mean_post_think_tok": round(sum(post_toks) / max(1, len(post_toks)), 1),
        "nat_close_rate": round(nat / max(1, total), 4), "error_breakdown": cats, "elapsed_sec": round(time.time() - t0, 1),
    }

def run_v25_eval(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path, traces_path = out_dir / str(args.report_name), out_dir / "v25_traces.jsonl"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in V25_ALL_ARMS:
            raise ValueError(f"Unsupported V25 arm '{a}'. Valid: {V25_ALL_ARMS}")
    batch_size, corpus_path = max(1, int(args.batch_size)), Path(args.corpus_path)

    benches = load_public_benchmarks(int(args.n_gsm8k), int(args.n_math500), int(args.n_arc))
    model, tok = load_frozen_bf16(args.base_model, device="cuda:0")
    P_null, U_null = _collect_nullspace_for_layers(model, tok, corpus_path, V25_CONTROL_LAYERS, rank=128, device="cuda:0")
    commit_op = extract_think_commit_operator_gpu(model, tok, corpus_path, layers=V25_CONTROL_LAYERS, alpha=float(args.commit_alpha), onset_tokens=int(args.commit_onset), ramp_tokens=int(args.commit_ramp), device="cuda:0")
    antiloop_op = extract_rank1_operator_gpu(model, tok, ANTILOOP_PIVOT_PAIRS_12, name="antiloop_pivot", P_null=P_null, U_null=U_null, layers=V25_CONTROL_LAYERS, alpha=float(args.antiloop_alpha), max_rel_norm=0.12, post_think_only=False, device="cuda:0")
    concise_op = extract_rank1_operator_gpu(model, tok, CONCISE_ANSWER_PAIRS_16, name="concise_answer", P_null=P_null, U_null=U_null, layers=V25_CONTROL_LAYERS, alpha=float(args.post_alpha), max_rel_norm=0.18, post_think_only=True, device="cuda:0")

    ctrl = V25TwoPhaseController(commit_op, antiloop_op, concise_op)
    ctrl.attach(model)
    report: dict[str, Any] = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model, "traces_jsonl": str(traces_path),
        "cfg": {"layers": list(V25_CONTROL_LAYERS), "commit_alpha": commit_op.alpha, "commit_onset": commit_op.onset_tokens, "commit_ramp": commit_op.ramp_tokens, "antiloop_alpha": antiloop_op.alpha, "post_alpha": concise_op.alpha, "post_max_rel_norm": concise_op.max_rel_norm},
        "batch_size": batch_size, "max_new_tokens": int(args.max_new_tokens), "benchmark_counts": {k: len(v) for k, v in benches.items()},
        "r1_ast": check_r1_ast_compliance(Path(__file__)),
        "fit_stats": {"think_commit": commit_op.fit_stats, "antiloop_pivot": antiloop_op.fit_stats, "concise_answer": concise_op.fit_stats},
        "arms": {}, "overall_delta_vs_base": {},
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
                ctrl.configure_arm(arm)
                ctrl.set_batch_think_state(None, None)
                report["arms"][arm] = {"harm_gate": eval_py_and_nullmc_simple(model, tok, corpus_path)}
                _atomic_write_json(rep_path, report)
                for bname, sys_p, matcher in bench_specs:
                    if benches[bname]:
                        report["arms"][arm][bname] = _eval_benchmark_v25(model, tok, ctrl, arm, bname, benches[bname], sys_p, matcher, batch_size, int(args.max_new_tokens), tfh)
                        report["arms"][arm]["elapsed_sec"] = round(time.time() - t_arm, 1)
                        report["overall_delta_vs_base"] = compute_overall_delta_vs_base(report["arms"])
                        _atomic_write_json(rep_path, report)
    finally:
        ctrl.detach()
        cleanup_cuda()
    _atomic_write_json(rep_path, report)
    return rep_path


# --- 6. Offline CPU Selftest (--selftest-cpu, Zero HF/Internet Dependency) ---

def run_cpu_selftest() -> dict[str, Any]:
    import torch
    t0 = time.time()
    torch.manual_seed(25)
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"
    assert len(ANTILOOP_PIVOT_PAIRS_12) == 12 and len(CONCISE_ANSWER_PAIRS_16) == 16
    assert_zero_banned_leak([" ".join(p) for p in ANTILOOP_PIVOT_PAIRS_12 + CONCISE_ANSWER_PAIRS_16], context="v25_selftest_pairs")

    # 1) Fair math500_match_v25 Grader Tests
    assert math500_match_v25("<think>ok</think> \\boxed{11\\sqrt{2}}", "11\\sqrt2")[0]
    assert math500_match_v25("<think>ok</think> \\boxed{11\\sqrt2}", "11\\sqrt{2}")[0]
    assert math500_match_v25("<think>ok</think> \\boxed{5}", "x=5")[0]
    assert math500_match_v25("<think>ok</think> \\boxed{x=5}", "5")[0]
    assert math500_match_v25("<think>ok</think> \\boxed{\\frac12}", "\\frac{1}{2}")[0]
    assert not math500_match_v25("<think>no</think> \\boxed{6}", "x=5")[0]
    assert not math500_match_v25("<think>no</think> \\boxed{11\\sqrt{3}}", "11\\sqrt2")[0]

    # 2) Fit B_think_commit, B_antiloop_pivot, B_concise_answer with orthogonal dark-space directions & P_null leak < 1e-5
    D, R = 64, 16
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    U_null, P_null, sc = Q[:, :R].contiguous(), (torch.eye(D) - Q[:, :R] @ Q[:, :R].T).contiguous(), Q[:, R : R + 8]
    p_map, u_map = {l: P_null for l in V25_CONTROL_LAYERS}, {l: U_null for l in V25_CONTROL_LAYERS}
    b_c, b_a, b_p = torch.randn(8, 8) @ sc.T, torch.randn(12, 8) @ sc.T, torch.randn(16, 8) @ sc.T
    commit_op = ContrastiveThinkCommitOperator(layers=V25_CONTROL_LAYERS, alpha=0.20, onset_tokens=192, ramp_tokens=512, device="cpu")
    st_c = commit_op.fit_from_paired_states({l: b_c + 2.5 * sc[:, 0] for l in V25_CONTROL_LAYERS}, {l: b_c - 2.5 * sc[:, 0] for l in V25_CONTROL_LAYERS}, p_map, U_null_by_layer=u_map)
    antiloop_op = Rank1ContrastiveOperator("antiloop_pivot", layers=V25_CONTROL_LAYERS, alpha=0.08, max_rel_norm=0.12, device="cpu")
    st_a = antiloop_op.fit_from_paired_states({l: b_a + 2.5 * sc[:, 1] for l in V25_CONTROL_LAYERS}, {l: b_a - 2.5 * sc[:, 1] for l in V25_CONTROL_LAYERS}, p_map, U_null=u_map)
    concise_op = Rank1ContrastiveOperator("concise_answer", layers=V25_CONTROL_LAYERS, alpha=0.18, max_rel_norm=0.18, device="cpu")
    st_p = concise_op.fit_from_paired_states({l: b_p + 2.5 * sc[:, 2] for l in V25_CONTROL_LAYERS}, {l: b_p - 2.5 * sc[:, 2] for l in V25_CONTROL_LAYERS}, p_map, U_null=u_map)
    max_leak = max(v["nullspace_leak_l2"] for d in (st_c, st_a, st_p) for v in d.values())
    assert max_leak < 1e-5, f"Nullspace leak too high: {max_leak}"

    # 3) Passive Tracker 0.0 Logit-Diff + B=4 Two-Phase Masking Proof
    ctrl = V25TwoPhaseController(commit_op, antiloop_op, concise_op)
    mock_tok = type("_T", (), {"encode": lambda self, s, add_special_tokens=False: [999] if s == "</think>" else [10]})()
    tracker = BatchedThinkStateTrackerLogitsProcessor(tokenizer=mock_tok, padded_prompt_len=4, batch_size=4, controller=ctrl)
    scores, h_b4, h_pre = torch.randn(4, 256), torch.randn(4, 1, D), torch.randn(4, 6, D)
    ids_b4 = torch.tensor([[1, 2, 3, 4, 999], [1, 2, 3, 4, 10], [1, 2, 3, 4, 999], [1, 2, 3, 4, 12]])
    logit_diff_max = float((tracker(ids_b4, scores) - scores).abs().max().item())
    assert logit_diff_max == 0.0 and tracker.think_closed == [True, False, True, False]
    ctrl.configure_arm("ARM_2_V25_TWOPHASE_DARKSPACE")
    d_trk = (ctrl.apply_layer_batched(15, h_b4) - h_b4).squeeze(1)
    assert abs(float(d_trk[0] @ concise_op.v_dir[15])) > 1e-4 and abs(float(d_trk[1] @ commit_op.v_commit[15])) > 1e-4 and abs(float(d_trk[1] @ concise_op.v_dir[15])) < 1e-5

    ctrl.set_batch_think_state(None, None)
    assert torch.equal(ctrl.apply_layer_batched(15, h_b4), h_b4) and torch.equal(ctrl.apply_layer_batched(15, h_pre), h_pre)

    # Row 0: no <think> | Row 1: in <think> (step 320 >= onset) | Row 2: after </think> | Row 3: in <think> (step 100 < onset)
    ctrl.set_batch_think_state([False, True, False, True], [0, 320, 210, 100], think_closed=[False, False, True, False])
    delta_b4 = (ctrl.apply_layer_batched(15, h_b4) - h_b4).squeeze(1)
    norms_b4 = [round(float(delta_b4[b].norm().item()), 6) for b in range(4)]
    v_c, v_a, v_p = commit_op.v_commit[15], antiloop_op.v_dir[15], concise_op.v_dir[15]
    assert norms_b4[0] == 0.0
    assert norms_b4[1] > 0.0 and abs(float(delta_b4[1] @ v_c)) > 1e-4 and abs(float(delta_b4[1] @ v_a)) > 1e-4 and abs(float(delta_b4[1] @ v_p)) < 1e-5
    assert norms_b4[2] > 0.0 and abs(float(delta_b4[2] @ v_p)) > 1e-4 and abs(float(delta_b4[2] @ v_c)) < 1e-5 and abs(float(delta_b4[2] @ v_a)) < 1e-5
    assert norms_b4[2] <= 0.18 * float(h_b4[2].norm().item()) + 1e-5
    assert norms_b4[3] > 0.0 and abs(float(delta_b4[3] @ v_c)) > 1e-4 and abs(float(delta_b4[3] @ v_a)) < 1e-5 and abs(float(delta_b4[3] @ v_p)) < 1e-5

    ctrl.configure_arm("ARM_0_BASE_4B")
    assert torch.equal(ctrl.apply_layer_batched(15, h_b4), h_b4)
    ctrl.configure_arm("ARM_1_V19_COMMIT_ONLY")
    d_arm1 = [(ctrl.apply_layer_batched(15, h_b4)[b] - h_b4[b]).norm().item() for b in range(4)]
    assert d_arm1[0] == 0.0 and d_arm1[1] > 0.0 and d_arm1[2] == 0.0 and d_arm1[3] > 0.0

    # 4) Trace JSONL roundtrip check
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "v25_traces.jsonl"
        res = classify_trace_outcome("<think>done</think> \\boxed{11\\sqrt{2}}", "11\\sqrt2", True, math500_match_v25)
        assert res["is_correct"] and res["category"] == "correct"
        tp.write_text(json.dumps({"id": "syn_0", **res, "post_think_tokens": 12}) + "\n", encoding="utf-8")
        assert json.loads(tp.read_text(encoding="utf-8").strip())["post_think_tokens"] == 12

    return {
        "status": "CPU_SELFTEST_PASS", "r1_ast_violations": ast_res["violation_count"],
        "n_antiloop_pairs": len(ANTILOOP_PIVOT_PAIRS_12), "n_concise_pairs": len(CONCISE_ANSWER_PAIRS_16),
        "max_nullspace_leak_l2": round(max_leak, 9), "logit_diff_max": logit_diff_max,
        "b4_twophase_norms": norms_b4, "arm1_commit_only_norms": [round(x, 6) for x in d_arm1],
        "math500_match_v25_verified": True, "arms_verified": list(V25_ALL_ARMS), "selftest_sec": round(time.time() - t0, 2),
    }

def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V25 Two-Phase Dark-Space Control on Frozen 4B")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--base-model", {"default": V25_BASE_MODEL}),
        ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}), ("--arms", {"default": ",".join(V25_ALL_ARMS)}),
        ("--commit-alpha", {"type": float, "default": 0.20}), ("--commit-onset", {"type": int, "default": 192}),
        ("--commit-ramp", {"type": int, "default": 512}), ("--antiloop-alpha", {"type": float, "default": 0.08}),
        ("--post-alpha", {"type": float, "default": 0.18}), ("--n-math500", {"type": int, "default": 48}),
        ("--n-gsm8k", {"type": int, "default": 48}), ("--n-arc", {"type": int, "default": 48}),
        ("--batch-size", {"type": int, "default": 16}), ("--max-new-tokens", {"type": int, "default": 2048}),
        ("--out-dir", {"default": "/content/v25_out"}), ("--report-name", {"default": "v25_twophase_report.json"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v25_twophase_cpu_selftest out=stdout")
        return
    print(f"OK run=v25_twophase_eval out={run_v25_eval(args)}")

if __name__ == "__main__":
    main()
