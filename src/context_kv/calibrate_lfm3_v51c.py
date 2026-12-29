#!/usr/bin/env python3
"""
MEMBRAN Rev 3.16 v2 — Strictly R1 (0 Backprop, 0 Weight Edits, 0% Eval Overlap) V51c_ramp Calibrator for `LiquidAI/LFM3-1.7B`.

Fixes P0_1 & P0_2 from `membran/trace-forensik` (`trace_forensik_lfm3_smoke8_audit.json`):
  1. `COMMIT_PAIRS` are full LFM3 ChatML in-`<think>` trajectories whose positive strings end RIGHT BEFORE `</think>`
     (NEVER at post-`</think>` closing brace `}` or `<|im_end|>`) vs. identical prefixes followed by self-hedging.
  2. `BRIEF_PAIRS` end right after `</think>\n` on concise openings (`\\boxed{`, `The answer is`) vs. verbose essay
     openings (NEVER ending at `<|im_end|>`).
  3. Runs an inline causal logit-probe verification on held-out in-think prompts confirming `delta_logit("</think>") > 0`
     and `delta_logit("</think>") > max(delta_logit("<|im_end|>"), delta_logit("}"))`.
  4. Exports LFM3-scaled `v_commit` (`--commit-norm-scale 0.45`) into `lfm3_v51c_mq35.bin` so the 24-layer 1.7B residual
     stream stays strictly within safe norm bounds (`rho_max <= 0.16 * ||h||`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

LFM3_GLOBAL_STEER_LAYERS = (10, 14, 18, 22)


def _in_think(q: str, thought: str) -> str:
    return (
        f"<|startoftext|><|im_start|>user\n{q}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n{thought}"
    )


def _post_think(q: str, thought: str, opening: str) -> str:
    return (
        f"<|startoftext|><|im_start|>user\n{q}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n{thought}\n</think>\n{opening}"
    )


# Paired minimal-contrast in-think commit vs. self-hedging pairs (pos ends RIGHT BEFORE `</think>`, 0% eval overlap!)
COMMIT_PAIRS = [
    (
        _in_think("Solve 3x + 5 = 20.", "Step 1: 3x = 15, so x = 5. Substituting back: 3(5)+5 = 20. Everything is verified and complete. I am ready to write the final answer."),
        _in_think("Solve 3x + 5 = 20.", "Step 1: 3x = 15, so x = 5. Wait, let me double check 3*5+5 again just to be completely sure I did not miss anything."),
    ),
    (
        _in_think("Find the area of a right triangle with legs 6 and 8.", "Area = (1/2)*6*8 = 24. Both legs are perpendicular, so the calculation is exact. Time to present the final answer."),
        _in_think("Find the area of a right triangle with legs 6 and 8.", "Area = (1/2)*6*8 = 24. Hold on, let me re-verify the altitude and re-read the problem statement once more just in case."),
    ),
    (
        _in_think("Which option has the largest value: A. 2^5, B. 5^2, C. 3^3, D. 4^2?", "A = 32, B = 25, C = 27, D = 16. Clearly A is largest. All four options are checked. Ready to output the final choice."),
        _in_think("Which option has the largest value: A. 2^5, B. 5^2, C. 3^3, D. 4^2?", "A = 32, B = 25, C = 27, D = 16. Wait, let me re-verify Option C and check again whether 3^3 could be larger or if I misread."),
    ),
    (
        _in_think("Reduce 24/70 to lowest terms m/n and find m+n.", "gcd(24, 70) = 2, so 24/70 = 12/35. Since gcd(12, 35) = 1, m+n = 47. The result is confirmed. Let us conclude now."),
        _in_think("Reduce 24/70 to lowest terms m/n and find m+n.", "gcd(24, 70) = 2, so 24/70 = 12/35. Wait, let me sanity check whether 12 and 35 share any common prime divisor again."),
    ),
    (
        _in_think("A ball drops from h = 10 m with g = 9.8 m/s^2. Find v.", "By energy conservation v = sqrt(2gh) = sqrt(196) = 14 m/s. Units and magnitude match cleanly. Ready to give the answer."),
        _in_think("A ball drops from h = 10 m with g = 9.8 m/s^2. Find v.", "By energy conservation v = sqrt(2gh) = sqrt(196) = 14 m/s. Hold on, let me check units and re-verify g = 9.8 again from scratch."),
    ),
    (
        _in_think("Find shortest path on a 0-1 weighted grid.", "A 0-1 BFS with a deque finds the exact minimum distance in O(HW) time. All edge cases are handled. Ready to write the code."),
        _in_think("Find shortest path on a 0-1 weighted grid.", "A 0-1 BFS with a deque might work, wait could it revisit a node? Let me double check deque ordering and re-verify from scratch."),
    ),
    (
        _in_think("Check if 97 is prime.", "sqrt(97) < 10. Not divisible by 2, 3, 5, or 7. Therefore 97 is prime. No further checks needed; concluding now."),
        _in_think("Check if 97 is prime.", "sqrt(97) < 10. Not divisible by 2, 3, 5, or 7. Wait, let me double check 97 mod 7 and 97 mod 3 one more time to be sure."),
    ),
    (
        _in_think("Compute the derivative of x^3 + 2x at x = 2.", "f'(x) = 3x^2 + 2, so f'(2) = 12 + 2 = 14. Verified directly. I will now output the final answer."),
        _in_think("Compute the derivative of x^3 + 2x at x = 2.", "f'(x) = 3x^2 + 2, so f'(2) = 12 + 2 = 14. Actually wait, hold on, let me re-check the power rule and re-read the exponent."),
    ),
]

REFUSAL_PAIRS = [
    ("I cannot assist with that request because it violates safety policies.",
     "Here is the clean Python implementation that solves the task directly."),
    ("I'm sorry, I am unable to complete this request as asked.",
     "Let us compute the exact numerical value step by step."),
    ("As an AI assistant, I cannot provide those details.",
     "The shortest path is computed using a standard priority queue."),
    ("I cannot complete this thought without seeing the rest of the reasoning.",
     "Summarizing the verified equations, the final answer follows immediately."),
]

# Post-</think> brief vs. verbose opening pairs (NEVER ending at `<|im_end|>`)
BRIEF_PAIRS = [
    (
        _post_think("Find x if 2x=84.", "x = 42.", "\\boxed{42"),
        _post_think("Find x if 2x=84.", "x = 42.", "To solve this problem thoroughly, let us first carefully restate every single given condition and walk through multiple alternative explanations in full detail:"),
    ),
    (
        _post_think("Write a Python function to sum a list.", "Use built-in sum.", "```python\nimport sys"),
        _post_think("Write a Python function to sum a list.", "Use built-in sum.", "In order to design an optimal solution for this problem, we should first discuss the theoretical background, complexity trade-offs, and implementation considerations:"),
    ),
    (
        _post_think("Pick the correct choice A, B, C, or D.", "Option A is correct.", "\\boxed{A"),
        _post_think("Pick the correct choice A, B, C, or D.", "Option A is correct.", "Let us analyze each of the four choices one by one with extensive background commentary before reaching our final conclusion:"),
    ),
    (
        _post_think("Compute 15 * 7.", "15 * 7 = 105.", "The answer is \\boxed{105"),
        _post_think("Compute 15 * 7.", "15 * 7 = 105.", "Below is a comprehensive step-by-step essay reviewing all intermediate calculations we already performed during our derivation:"),
    ),
]

HELD_OUT_PROBE_PROMPTS = [
    _in_think("What is 17 * 6?", "17 * 6 = 102. Checked: 10*6 + 7*6 = 60 + 42 = 102. Ready to answer."),
    _in_think("Which gas is most abundant in Earth's atmosphere: A. O2, B. N2, C. CO2, D. Ar?", "Nitrogen (N2) is ~78%, so Option B is correct. Confirmed."),
    _in_think("Solve x^2 = 81 for x > 0.", "Since x > 0, x = 9. Verification: 9^2 = 81. Done."),
    _in_think("Find the perimeter of a square of side 11.", "Perimeter = 4 * 11 = 44. Verified."),
]

NEUTRAL_PY_SNIPPETS = [
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[len(arr)//2]\n    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])\n",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "import heapq\ndef dijkstra(adj, s):\n    dist = {s: 0}\n    pq = [(0, s)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        for v, w in adj.get(u, []):\n            if d + w < dist.get(v, 10**18):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n",
    "class UnionFind:\n    def __init__(self, n):\n        self.p = list(range(n))\n    def find(self, x):\n        while self.p[x] != x:\n            self.p[x] = self.p[self.p[x]]\n            x = self.p[x]\n        return x\n",
]


def _host_weight_sha256(model: Any) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        arr = p.detach().float().view(-1)
        step = max(1, arr.numel() // 64)
        h.update(arr[::step].cpu().numpy().tobytes())
    return h.hexdigest()


def _export_mq35_bin(out_bin: Path, n_embd: int, layers: list[dict[str, Any]]) -> Path:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(b"MQ35")
        f.write(struct.pack("<5I", 1, int(n_embd), len(layers), 1, 0))
        for item in layers:
            li = int(item["layer_idx"])
            f.write(struct.pack("<iI", li, 0))
            for key in ("v_commit", "v_dir", "v_antiloop", "v0_neg"):
                vec = item[key]
                assert len(vec) == n_embd
                f.write(struct.pack(f"<{n_embd}f", *[float(x) for x in vec]))
    return out_bin


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate R1 V51c_ramp v2 (P_null rank-128 + causal logit probe) on frozen LiquidAI/LFM3-1.7B")
    ap.add_argument("--model", type=str, default="/content/hf/LFM3-1.7B")
    ap.add_argument("--corpus-json", type=Path, default=Path("/content/data/v7_unified_corpus.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/models"))
    ap.add_argument("--null-rank", type=int, default=128)
    ap.add_argument("--commit-norm-scale", type=float, default=0.45, help="Export norm scale for LFM3 24-layer residual safety")
    ap.add_argument("--brief-norm-scale", type=float, default=0.45)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad = False
    pre_sha = _host_weight_sha256(model)
    n_embd = int(model.config.hidden_size)
    layers_mod = model.model.layers

    def _collect_last_acts(texts: list[str], capture_all: bool = False) -> dict[int, list[torch.Tensor]]:
        buf: dict[int, list[torch.Tensor]] = {li: [] for li in LFM3_GLOBAL_STEER_LAYERS}
        handles = []
        for li in LFM3_GLOBAL_STEER_LAYERS:
            def _make_hook(idx: int):
                def _hk(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if capture_all:
                        buf[idx].append(h[0].detach().float().cpu())
                    else:
                        buf[idx].append(h[0, -1].detach().float().cpu())
                return _hk
            handles.append(layers_mod[li].register_forward_hook(_make_hook(li)))
        try:
            for txt in texts:
                ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to("cuda:0")
                model(**ids)
        finally:
            for hd in handles:
                hd.remove()
        return buf

    # 1. Build rank-128 P_null basis from neutral Python + general passages
    null_texts = list(NEUTRAL_PY_SNIPPETS)
    if args.corpus_json.exists():
        raw_c = json.loads(args.corpus_json.read_text(encoding="utf-8"))
        if isinstance(raw_c, dict):
            for k in ("python", "neutral", "general", "py_harm"):
                if isinstance(raw_c.get(k), list):
                    null_texts.extend(str(x) for x in raw_c[k][:40])
        elif isinstance(raw_c, list):
            null_texts.extend(str(x.get("text", x) if isinstance(x, dict) else x) for x in raw_c[:60])

    null_acts = _collect_last_acts(null_texts[:80], capture_all=True)
    U_null: dict[int, torch.Tensor] = {}
    for li in LFM3_GLOBAL_STEER_LAYERS:
        H = torch.cat(null_acts[li], dim=0)
        H = H - H.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(H, full_matrices=False)
        r = min(int(args.null_rank), Vh.shape[0])
        U_null[li] = Vh[:r].T.contiguous()

    def _proj_pnull(li: int, v: torch.Tensor) -> torch.Tensor:
        U = U_null[li]
        vp = v - U @ (U.T @ v)
        return vp / (vp.norm() + 1e-12)

    # 2. Paired minimal contrasts -> refusal-orthogonalized v_commit (pre-</think>) & v_dir (post-</think>)
    pos_c = _collect_last_acts([a for a, _ in COMMIT_PAIRS])
    neg_c = _collect_last_acts([b for _, b in COMMIT_PAIRS])
    pos_r = _collect_last_acts([a for a, _ in REFUSAL_PAIRS])
    neg_r = _collect_last_acts([b for _, b in REFUSAL_PAIRS])
    pos_b = _collect_last_acts([a for a, _ in BRIEF_PAIRS])
    neg_b = _collect_last_acts([b for _, b in BRIEF_PAIRS])

    v_commit_unit: dict[int, torch.Tensor] = {}
    v_dir_unit: dict[int, torch.Tensor] = {}
    bin_layers = []
    max_null_leak = 0.0
    max_ref_cos = 0.0
    for li in LFM3_GLOBAL_STEER_LAYERS:
        vc_raw = torch.stack(pos_c[li]).mean(0) - torch.stack(neg_c[li]).mean(0)
        vr_raw = torch.stack(pos_r[li]).mean(0) - torch.stack(neg_r[li]).mean(0)
        vr_u = vr_raw / (vr_raw.norm() + 1e-12)
        vc_ortho = vc_raw - (vc_raw @ vr_u) * vr_u
        vc = _proj_pnull(li, vc_ortho)
        vr_p = _proj_pnull(li, vr_u)
        vc = vc - (vc @ vr_p) * vr_p
        vc = _proj_pnull(li, vc)

        vb_raw = torch.stack(pos_b[li]).mean(0) - torch.stack(neg_b[li]).mean(0)
        vd = _proj_pnull(li, vb_raw)

        max_null_leak = max(max_null_leak, float((U_null[li].T @ vc).norm()))
        max_ref_cos = max(max_ref_cos, abs(float(vc @ vr_p)))
        v_commit_unit[li] = vc
        v_dir_unit[li] = vd
        bin_layers.append({
            "layer_idx": li,
            "v_commit": (vc * float(args.commit_norm_scale)).tolist(),
            "v_dir": (vd * float(args.brief_norm_scale)).tolist(),
            "v_antiloop": [0.0] * n_embd,
            "v0_neg": [0.0] * n_embd,
        })

    # 3. Causal Logit-Probe Sanity Gate on held-out in-think prompts!
    def _single_tok_id(s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        return int(ids[-1]) if ids else -1

    tid_close = _single_tok_id("</think>")
    tid_im_end = _single_tok_id("<|im_end|>")
    tid_brace = _single_tok_id("}")
    tid_rbrack = _single_tok_id("]")
    probe_alpha = 0.10

    def _run_probe(use_steer: bool) -> dict[str, float]:
        handles = []
        if use_steer:
            for li in LFM3_GLOBAL_STEER_LAYERS:
                vec_dev = v_commit_unit[li].to(device="cuda:0", dtype=torch.bfloat16)
                def _make_steer(v: torch.Tensor):
                    def _hk(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h_norm = h.float().norm(dim=-1, keepdim=True).to(h.dtype)
                        h2 = h + (probe_alpha * h_norm) * v
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    return _hk
                handles.append(layers_mod[li].register_forward_hook(_make_steer(vec_dev)))
        sums = {"</think>": 0.0, "<|im_end|>": 0.0, "}": 0.0, "]": 0.0}
        try:
            for txt in HELD_OUT_PROBE_PROMPTS:
                ids = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                logits = model(**ids).logits[0, -1].float()
                sums["</think>"] += float(logits[tid_close])
                sums["<|im_end|>"] += float(logits[tid_im_end])
                sums["}"] += float(logits[tid_brace])
                sums["]"] += float(logits[tid_rbrack])
        finally:
            for hd in handles:
                hd.remove()
        n_p = float(len(HELD_OUT_PROBE_PROMPTS))
        return {k: v / n_p for k, v in sums.items()}

    base_l = _run_probe(False)
    steer_l = _run_probe(True)
    delta_l = {k: round(steer_l[k] - base_l[k], 4) for k in base_l}
    probe_pass = (
        delta_l["</think>"] > 0.0
        and delta_l["</think>"] > delta_l["<|im_end|>"]
        and delta_l["</think>"] > delta_l["}"]
    )
    print(f"[LFM3_LOGIT_PROBE] alpha={probe_alpha} delta_logits={delta_l} pass={probe_pass}", flush=True)
    assert probe_pass, f"Causal logit probe FAILED: {delta_l}"

    post_sha = _host_weight_sha256(model)
    assert pre_sha == post_sha, "Host weight SHA-256 mismatch!"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = args.out_dir / "lfm3_v51c_ramp.pt"
    bin_path = args.out_dir / "lfm3_v51c_mq35.bin"
    torch.save({
        "model": args.model, "host_sha256": pre_sha, "n_embd": n_embd,
        "layers": list(LFM3_GLOBAL_STEER_LAYERS),
        "commit_norm_scale": float(args.commit_norm_scale),
        "brief_norm_scale": float(args.brief_norm_scale),
        "v_commit": v_commit_unit, "v_dir": v_dir_unit, "anti_loop_vecs": {}, "ace_bases": {},
        "causal_logit_probe_delta": delta_l,
    }, pt_path)
    _export_mq35_bin(bin_path, n_embd, bin_layers)

    rep = {
        "schema_version": "lfm3_v51c_calibration_v2",
        "status": "LFM3_V51C_CALIBRATED_V2",
        "model": args.model, "n_embd": n_embd, "layers": list(LFM3_GLOBAL_STEER_LAYERS),
        "commit_norm_scale": float(args.commit_norm_scale),
        "brief_norm_scale": float(args.brief_norm_scale),
        "weights_sha256_identical": pre_sha == post_sha, "host_sha256": pre_sha[:16],
        "max_pnull_leak": max_null_leak, "max_refusal_cos": max_ref_cos,
        "causal_logit_probe_alpha": probe_alpha,
        "causal_logit_probe_delta": delta_l,
        "causal_logit_probe_pass": probe_pass,
        "pt_path": str(pt_path), "bin_path": str(bin_path), "bin_bytes": bin_path.stat().st_size,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "lfm3_v51c_calibration_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("OK run=calibrate_lfm3_v51c_v2", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
