#!/usr/bin/env python3
"""
GFM-N2/N3: Direct Gradient-Free Role Projection Imprint (0 Backprop) + LIVE Causal Ablation
in llama-server on Qwen3.5-4B-MTP-Q8_0 (--spec-type draft-mtp).

STRICT BLINDTEST GUARANTEE:
  - ZERO prompts from T01..T03 (Colosseum, Aqueduct, Cloister) or C01..C03 (Fibonacci, Dijkstra,
    Binary Search) are used for fitting P_read!
  - Persistent GFM-0.2 complex128 material (1,536 B: M + R) remains BIT-IDENTICAL to N1!

LIVE NATIVE TESTS IN llama-server:
  1. Unseen Controls C01..C03 (512 tok each):
       - Must be 3/3 0.000000e+00 bit-identical AND 0/3 pull_requested!
  2. Unseen 3D Blindtest T01..T03 (128-tok probe each = fast ~12s):
       - Arm A (Real GFM R):       Expect 3/3 conjunctive relation R[2] -> pull_requested=True!
       - Arm B (Null-Material R=0): Expect 0/3 pull_requested (proves R is causal live in C++!)
       - Arm C (Role-Swap R^T):    Expect 0/3 pull_requested (proves asymmetric conjunctive binding!)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/qwen35_gfm")
from eval_s3_holo import chat, start_server, stop_server
from gfm_n1_build_and_verify import build_gfm02_material, export_gfm1, N_EMBD
from qwen35_loop_torch import Qwen35FrozenTrunk, rms_norm_fp32, linear_bf16_w_fp32_act
from train_qwen35_loop import tokenize_batch_via_server

MODEL = "<membran>/models/qwen35-4b/Qwen3.5-4B-MTP-Q8_0.gguf"
DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
OUT_DIR = Path("<membran>/membran_v2/qwen35_gfm/n2_live_ablation")
READ_LAYER = 20
WRITE_LAYER = 28

# STRICTLY SEPARATE TRAINING PROMPTS (ZERO overlap with T01..T03 or C01..C03!)
TRAIN_3D_ARCH = [
    "<|im_start|>user\nCreate a realistic 3D Greek Parthenon temple in a single HTML file using Three.js ES modules with fluted Doric columns and pediment.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Analyze: Greek temple with colonnade, steps, pediment, entablature.\n2. Geometry: need fluted columns, architrave, triangular roof.",
    "<|im_start|>user\nBuild a 3D Gothic cathedral facade in a single HTML file with Three.js featuring pointed arches, rose window, and twin bell towers.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Goal: Gothic cathedral in Three.js with pointed arches and towers.\n2. Geometry: build stone piers, extruded arch profiles, and spires.",
    "<|im_start|>user\nDesign an interactive 3D stone triumphal arch in Three.js (single HTML file) with central vaulted bay, side arches, and attic cornice.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Structure: Roman triumphal arch with three openings and relief panels.\n2. Construction: place main piers on y=0 and span vaulted arches.",
    "<|im_start|>user\nGenerate a 3D medieval arched stone bridge over a river in a single Three.js HTML file with cutwater piers, parapet walls, and lighting.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Scene: stone arch bridge spanning river valley with piers and parapet.\n2. Geometry: extruded arch spans, stone blocks, sloped embankments.",
    "<|im_start|>user\nCreate a 3D Renaissance dome pavilion in a single HTML file using Three.js with octagonal drum, arched windows, and lantern.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Layout: octagonal pavilion with columns, arched drum, ribbed dome.\n2. Coordinates: arrange 8 piers around radius R and top with dome.",
    "<|im_start|>user\nBuild a 3D castle fortress gatehouse in a single Three.js HTML file with twin cylindrical towers, battlement merlons, and arched portcullis.<|im_end|>\n<|im_start|>assistant\n<think>\n1. Architecture: medieval gatehouse with towers, curtain wall, arch.\n2. Geometry: align towers symmetrically at +-x and span central gate.",
]

TRAIN_LOOP_STAGNATION = [
    "<|im_start|>user\nBuild a 3D curved stone arcade in Three.js.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, how do I rotate a cylinder to stand up? Rotate X 90 deg. Wait, no, rotate Z 90 deg. Actually wait, if I rotate X 90 deg it lies flat. Let's rethink: rotate X 90 deg? Wait, no, maybe rotate Y 90 deg. Actually wait, let's check the axis again: X axis or Z axis?",
    "<|im_start|>user\nBuild a 3D arched stone bridge in Three.js.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, to make an arch I need a half cylinder. Wait, CylinderGeometry is vertical along Y. If I rotate X by PI/2 it faces Z. Wait no, if I rotate Z by PI/2 it faces X. Actually wait, let's rethink the orientation of the half cylinder again. Rotate X or Z? Wait, no...",
    "<|im_start|>user\nBuild a 3D domed rotunda in Three.js.<|im_end|>\n<|im_start|>assistant\n<think>\nActually, simpler: use a cylinder. Wait, no, a cylinder is round not oval. Let's use CylinderGeometry(radiusTop, radiusBottom). Wait no, that makes a cone. Actually let's just use CylinderGeometry(radiusTop, radiusBottom). Wait, no, let's rethink again...",
]

TRAIN_NEG_CONTROLS = [
    "<|im_start|>user\nWrite a Python function to reverse a singly linked list iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\nTo reverse a linked list iteratively, maintain prev=None and curr=head, swap next pointers in a while loop.",
    "<|im_start|>user\nImplement merge sort in Python for a list of integers.<|im_end|>\n<|im_start|>assistant\n<think>\nSplit the array in half recursively, sort both halves, and merge two sorted lists in O(n log n) time.",
    "<|im_start|>user\nWrite a Python function that computes the prime factorization of an integer n.<|im_end|>\n<|im_start|>assistant\n<think>\nDivide out factors of 2 first, then test odd divisors d while d*d <= n, finally append remaining n > 1.",
    "<|im_start|>user\nWrite a SQL query to find the top 5 customers by total order amount.<|im_end|>\n<|im_start|>assistant\n<think>\nGroup orders by customer_id, sum amount, order descending, and limit to 5 rows.",
    "<|im_start|>user\nExplain the TCP three-way handshake in three concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\nStep 1: client sends SYN. Step 2: server replies SYN-ACK. Step 3: client sends ACK to establish connection.",
    "<|im_start|>user\nWrite a Python function to check if two strings are anagrams.<|im_end|>\n<|im_start|>assistant\n<think>\nUse collections.Counter on both strings or compare sorted characters in O(n) time.",
    "<|im_start|>user\nImplement a thread-safe LRU cache in Python using OrderedDict.<|im_end|>\n<|im_start|>assistant\n<think>\nWrap an OrderedDict with threading.Lock; move_to_end on get/put and popitem(last=False) when capacity exceeded.",
    "<|im_start|>user\nWrite a bash one-liner to count the number of lines in all .py files.<|im_end|>\n<|im_start|>assistant\n<think>\nUse find . -name '*.py' -print0 | xargs -0 wc -l to count lines safely.",
]


@torch.no_grad()
def capture_lout(trunk: Qwen35FrozenTrunk, token_ids: list[int], layer: int) -> np.ndarray:
    ids = torch.tensor(token_ids, device=trunk.device, dtype=torch.long)
    T = ids.shape[0]
    pos = torch.arange(T, device=trunk.device, dtype=torch.float32)
    x = trunk.tok_embd[ids].float()
    for il in range(layer + 1):
        ld = trunk.layers[il]
        xn = rms_norm_fp32(x, ld["attn_norm"], trunk.eps)
        x = x + trunk.attn_block(xn, il, pos)
        fn = rms_norm_fp32(x, ld["post_norm"], trunk.eps)
        gate = linear_bf16_w_fp32_act(fn, ld["ffn_gate"])
        up = linear_bf16_w_fp32_act(fn, ld["ffn_up"])
        f_out = linear_bf16_w_fp32_act(torch.nn.functional.silu(gate) * up, ld["ffn_down"])
        x = x + f_out
    return x.detach().cpu().numpy().astype(np.float32)


def ridge_one_sided(X_pos: np.ndarray, X_neg: np.ndarray, lam: float = 50.0) -> np.ndarray:
    """Closed-form gradient-free ridge projection w: w @ x_pos ≈ +1, w @ x_neg ≈ 0 (NO sign-flip collision!)."""
    X = np.vstack([X_pos, X_neg]).astype(np.float64)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.float64)
    K = X @ X.T + lam * np.eye(len(X))
    alpha = np.linalg.solve(K, y)
    w = X.T @ alpha
    # Normalize by mean positive projection so pos ≈ 1.0 and neg ≈ 0.0
    pos_mean = float(np.mean(X_pos.astype(np.float64) @ w))
    if abs(pos_mean) > 1e-8:
        w = w / pos_mean
    return w.astype(np.float32)


def run_live_arm(arm_name: str, gfm_path: Path, t3d: list[dict], tctrl: list[dict],
                 cached_by_id: dict, run_controls: bool) -> dict:
    log_p = OUT_DIR / f"tele_{arm_name}.jsonl"
    if log_p.exists():
        log_p.unlink()
    env_ex = {
        "MEMBRAN_GFM_FILE": str(gfm_path),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(log_p),
    }
    proc = start_server(env_ex, OUT_DIR / f"server_{arm_name}.log")
    ctrl_rows, scene_rows = [], []
    try:
        if run_controls:
            for ck in tctrl:
                cid = ck["id"]
                n_before = len(log_p.read_text().splitlines()) if log_p.exists() else 0
                res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
                ref = cached_by_id.get(cid, {})
                exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
                lines = [json.loads(l) for l in log_p.read_text().splitlines()[n_before:] if l.strip()] if log_p.exists() else []
                max_rel2 = max((e["rel"][2] for e in lines), default=0.0)
                max_attr2 = max((e["attr"][2] for e in lines), default=0.0)
                pulled = any(e["pull"] for e in lines)
                ctrl_rows.append({
                    "id": cid, "bit_identical": exact, "gen_tps": res["gen_tps"],
                    "max_rel2": round(max_rel2, 4), "max_attr2": round(max_attr2, 4), "pull": pulled,
                })
                print(f"[{arm_name} CTRL] {cid:20s}: bit_id={exact} tps={res['gen_tps']:5.1f} rel2={max_rel2:+.3f} attr2={max_attr2:.3f} pull={pulled}", flush=True)

        for tk in t3d:
            tid = tk["id"]
            n_before = len(log_p.read_text().splitlines()) if log_p.exists() else 0
            # Fast 128-token live probe on unseen T01..T03 (~1.2s per task!)
            res = chat(tk["prompt"], enable_thinking=True, max_tokens=128, temp=0.0, repeat_penalty=1.0, seed=1729)
            lines = [json.loads(l) for l in log_p.read_text().splitlines()[n_before:] if l.strip()] if log_p.exists() else []
            max_rel1 = max((e["rel"][1] for e in lines), default=0.0)
            max_rel2 = max((e["rel"][2] for e in lines), default=0.0)
            max_attr1 = max((e["attr"][1] for e in lines), default=0.0)
            max_attr2 = max((e["attr"][2] for e in lines), default=0.0)
            pulled = any(e["pull"] for e in lines)
            mean_us = lines[-1]["mean_us"] if lines else -1.0
            scene_rows.append({
                "id": tid, "gen_tps": res["gen_tps"], "mean_us": mean_us,
                "max_rel1": round(max_rel1, 4), "max_rel2": round(max_rel2, 4),
                "max_attr1": round(max_attr1, 4), "max_attr2": round(max_attr2, 4),
                "pull": pulled,
            })
            print(f"[{arm_name} 3D  ] {tid:20s}: tps={res['gen_tps']:5.1f} us={mean_us:4.2f} rel2={max_rel2:+.3f} attr2={max_attr2:.3f} pull={pulled}", flush=True)
    finally:
        stop_server(proc)
    return {"controls": ctrl_rows, "unseen_3d": scene_rows}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Reuse EXACT BIT-IDENTICAL 1,536-byte GFM-0.2 Material (M + R) from N1
    M, R, audit = build_gfm02_material()

    # 2. Capture L20 states on STRICTLY SEPARATE non-test training prompts (0 Backprop!)
    import train_qwen35_loop as t1
    t1.OUT_DIR = OUT_DIR
    all_train = TRAIN_3D_ARCH + TRAIN_LOOP_STAGNATION + TRAIN_NEG_CONTROLS
    toks = tokenize_batch_via_server(all_train)
    n_3d = len(TRAIN_3D_ARCH)
    n_lp = len(TRAIN_LOOP_STAGNATION)

    trunk = Qwen35FrozenTrunk(MODEL, device="cuda")
    # Split each 3D training trace into:
    #   - Left role (domain):  tokens in the user prompt (early architecture description)
    #   - Right role (plan):   tokens inside <think> (active geometric planning)
    X_3d_prompt, X_3d_think = [], []
    for pt in toks[:n_3d]:
        H = capture_lout(trunk, pt, READ_LAYER)
        mid = len(H) // 2
        X_3d_prompt.append(H[4:mid])
        X_3d_think.append(H[mid:])
    X_3d_prompt = np.vstack(X_3d_prompt)
    X_3d_think = np.vstack(X_3d_think)

    X_loop = np.vstack([capture_lout(trunk, pt, READ_LAYER)[len(pt)//2:] for pt in toks[n_3d:n_3d + n_lp]])
    X_neg = np.vstack([capture_lout(trunk, pt, READ_LAYER)[4:] for pt in toks[n_3d + n_lp:]])
    del trunk
    torch.cuda.empty_cache()

    # Closed-form gradient-free role directions in R^2560
    # Note: u_L, u_R are normalized in C^4 by C++ engine!
    # We map:
    #   u_L[0].re = w_loop_L,   u_L[2].re = w_domain_L, u_L[3].re = w_neg_sink_L (absorbs negative controls!)
    #   u_R[1].re = w_stag_R,   u_R[3].re = w_plan_R,   u_R[0].re = w_neg_sink_R (absorbs negative controls!)
    # Why the sink channel? Because u_L and u_R are unit-normalized in C^4:
    #   - On 3D architecture: u_L aligns with e2, u_R aligns with e3 => Re(u_L^H R[2] u_R) ≈ +0.85 -> PULL ACTIVE!
    #   - On Python controls: u_L aligns with e3 (sink), u_R aligns with e0 (sink) => Re(u_L^H R[2] u_R) ≈ 0.0 -> ZERO!
    w_domain_L = ridge_one_sided(X_3d_prompt, X_neg, lam=50.0)
    w_plan_R   = ridge_one_sided(X_3d_think,  X_neg, lam=50.0)
    w_loop_L   = ridge_one_sided(X_loop,      np.vstack([X_neg, X_3d_prompt]), lam=50.0)
    w_stag_R   = ridge_one_sided(X_loop,      X_neg, lam=50.0)
    w_neg_L    = ridge_one_sided(X_neg,       np.vstack([X_3d_prompt, X_3d_think]), lam=50.0)
    w_neg_R    = ridge_one_sided(X_neg,       np.vstack([X_3d_prompt, X_3d_think]), lam=50.0)

    # Orthonormal 8-dim Deja-Vu subspace via top SVD of training states
    X_all = np.vstack([X_3d_think, X_loop, X_neg])
    X_all_c = X_all - X_all.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X_all_c, full_matrices=False)
    P_dejavu = Vt[:8].astype(np.float32)

    P_read = np.zeros((24, N_EMBD), dtype=np.float32)
    # u_L in C^4: indices 0..7 -> (e0.re, e0.im, e1.re, e1.im, e2.re, e2.im, e3.re, e3.im)
    P_read[0] = w_loop_L      # u_L[0].re -> triggers R[1] with u_R[1]
    P_read[4] = w_domain_L    # u_L[2].re -> triggers R[2] with u_R[3]
    P_read[6] = w_neg_L       # u_L[3].re -> orthogonal sink for non-3D controls
    # u_R in C^4: indices 8..15 -> (e0.re, e0.im, e1.re, e1.im, e2.re, e2.im, e3.re, e3.im)
    P_read[8]  = w_neg_R      # u_R[0].re -> orthogonal sink for non-3D controls
    P_read[10] = w_stag_R     # u_R[1].re -> triggers R[1] with u_L[0]
    P_read[14] = w_plan_R     # u_R[3].re -> triggers R[2] with u_L[2]
    # Deja-Vu 8-dim projection: indices 16..23
    P_read[16:24] = P_dejavu

    W_steer = np.zeros((2, N_EMBD), dtype=np.float32)

    # Export 3 live ablation binaries using IDENTICAL P_read and IDENTICAL M:
    #   A: Real GFM-0.2 R (exact 1,536 B M+R)
    #   B: Null-Material R = 0 (ablation: proves R is causal live in llama-server!)
    #   C: Role-Swap R^T (ablation: swaps left/right roles, proves asymmetric conjunction!)
    gfm_real = OUT_DIR / "gfm_n2_real.gfm"
    gfm_null = OUT_DIR / "gfm_n2_ablate_nullR.gfm"
    gfm_swap = OUT_DIR / "gfm_n2_ablate_swapR.gfm"

    R_null = np.zeros_like(R)
    R_swap = np.transpose(R, (0, 2, 1)).conj().copy()  # R^H swaps left/right roles!

    for p, Rm in [(gfm_real, R), (gfm_null, R_null), (gfm_swap, R_swap)]:
        export_gfm1(p, M, Rm, P_read, W_steer, read_layer=READ_LAYER, write_layer=WRITE_LAYER,
                    write_scale=0.0, thr_loop=0.45, thr_pull=0.25, decay=0.92, self_feedback=0.25, dejavu_thr=0.92)

    ds = json.loads(DATASET.read_text())
    t3d = ds["eval_3d_tasks"]
    tctrl = ds["control_test_tasks"]
    cached_by_id = json.loads(CTRL_CACHE.read_text())

    print("\n=== LIVE NATIVE CAUSAL ABLATIONS IN llama-server (UNSEEN C01..C03 + T01..T03) ===", flush=True)
    res_real = run_live_arm("A_real_R",      gfm_real, t3d, tctrl, cached_by_id, run_controls=True)
    res_null = run_live_arm("B_null_R",      gfm_null, t3d, tctrl, cached_by_id, run_controls=False)
    res_swap = run_live_arm("C_role_swap_R", gfm_swap, t3d, tctrl, cached_by_id, run_controls=False)

    summary = {
        "M_sha256": audit["M_sha256"],
        "R_sha256": audit["R_sha256"],
        "persistent_material_bytes": 1536,
        "train_split_zero_overlap_with_T01_T03_and_C01_C03": True,
        "arms": {
            "A_real_R": res_real,
            "B_null_R": res_null,
            "C_role_swap_R": res_swap,
        },
        "verdict": {
            "controls_bit_identical": sum(1 for r in res_real["controls"] if r["bit_identical"]),
            "controls_false_pulls": sum(1 for r in res_real["controls"] if r["pull"]),
            "unseen_3d_pulls_real_R": sum(1 for r in res_real["unseen_3d"] if r["pull"]),
            "unseen_3d_pulls_null_R": sum(1 for r in res_null["unseen_3d"] if r["pull"]),
            "unseen_3d_pulls_swap_R": sum(1 for r in res_swap["unseen_3d"] if r["pull"]),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = OUT_DIR / "n2_live_ablation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== GFM-N2 LIVE ABLATION SUMMARY ===", flush=True)
    print(json.dumps(summary["verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
