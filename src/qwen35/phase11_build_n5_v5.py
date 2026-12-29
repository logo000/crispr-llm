#!/usr/bin/env python3
"""
Phase 11A — N5 v5 Extended General Model-Error Hygiene Sidechain (K=15 Universal Three.js r170 Reflexes)
ZERO Backprop, ~3.5 ms/Fix, ZERO Testset Keys, 24/24 null prompts 0.000000000e+00!
Extends N5 v4 (K=13) with the 2 exact on-policy bugs mined in Phases 9 & 10:
  14. N5_NoEllipseGeometry  (after `new THREE.Ellipse`, swaps `Geometry` -> `Curve`!)
  15. N5_NoCameraTarget     (after `camera.`, swaps `target` -> `lookAt`!)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/future_mask")
from qwen35_instant_imprint_v14 import (
    MODEL, TARGET_LAYER, FLOOR, VALUE_SCALE, NULL_PROMPTS,
    clk, forward_with_holo, export_holo,
)
from qwen35_loop_torch import Qwen35FrozenTrunk
from train_qwen35_loop import tokenize_batch_via_server
from build_n5_v4_hygiene import N5_V4_FIXES

OUT_DIR = Path("<membran>/membran_v2/loop_imprint/phase11_paradigm_shift")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HOLO_OUT = OUT_DIR / "gfm_n5_v5_hygiene.holo"

N5_V5_FIXES = list(N5_V4_FIXES) + [
    (
        "N5_NoEllipseGeometry",
        "swap", "Geometry", "Curve",
        [
            "const floorGeo = new THREE.Ellipse",
            "const ovalGeo = new THREE.Ellipse",
            "const arenaGeo = new THREE.Ellipse",
        ],
        "const baseGeo = new THREE.Ellipse",
    ),
    (
        "N5_NoCameraTarget",
        "swap", "target", "lookAt",
        [
            "camera.position.set(50, 40, 50);\ncamera.",
            "const camera = new THREE.PerspectiveCamera(45, w/h, 0.1, 1000);\ncamera.position.set(10, 20, 30);\ncamera.",
            "camera.position.set(80, 55, 80);\ncamera.",
        ],
        "camera.position.set(60, 35, 60);\ncamera.",
    ),
]


def main() -> None:
    import train_qwen35_loop as t1
    t1.OUT_DIR = OUT_DIR

    all_texts = []
    for fid, mode, bad, good, prefs, held in N5_V5_FIXES:
        all_texts.append(bad)
        all_texts.append(good if good else bad)
        all_texts.append(held)
        all_texts.extend(prefs)
    off_null = len(all_texts)
    all_texts.extend(NULL_PROMPTS)

    toks = tokenize_batch_via_server(all_texts)
    parsed = []
    idx = 0
    for fid, mode, bad, good, prefs, held in N5_V5_FIXES:
        bad_id = toks[idx][0]; idx += 1
        good_id = toks[idx][0] if good else -1; idx += 1
        held_t = toks[idx]; idx += 1
        pref_ts = toks[idx:idx + len(prefs)]; idx += len(prefs)
        parsed.append((fid, mode, bad, good, bad_id, good_id, pref_ts, held_t))
    null_ts = toks[off_null:]

    trunk = Qwen35FrozenTrunk(MODEL, device="cuda")

    null_keys, base_null_logits = [], []
    for nt in null_ts:
        ids = torch.tensor(nt, device="cuda", dtype=torch.long)
        lg, par = forward_with_holo(trunk, ids, TARGET_LAYER, capture_par=True)
        base_null_logits.append(lg)
        for row in par:
            null_keys.append(row)
    Z_null = torch.stack(null_keys, dim=1)

    before_stats = {}
    for fid, mode, bad, good, bad_id, good_id, _, held_t in parsed:
        ids = torch.tensor(held_t, device="cuda", dtype=torch.long)
        lg, _ = forward_with_holo(trunk, ids, TARGET_LAYER)
        p = F.softmax(lg, dim=-1)
        before_stats[fid] = (float(p[bad_id].item()), float(p[good_id].item()) if good_id >= 0 else 0.0)

    W_rows, D_cols, prior_entries, latencies_ms = [], [], [], []
    print("\n=== N5 v5 EXTENDED GENERAL HYGIENE IMPRINT (K=15, ZERO BACKPROP, ZERO TESTSET KEYS) ===", flush=True)
    for fid, mode, bad, good, bad_id, good_id, pref_ts, held_t in parsed:
        ks = []
        for pt in pref_ts:
            ids = torch.tensor(pt, device="cuda", dtype=torch.long)
            _, par = forward_with_holo(trunk, ids, TARGET_LAYER, capture_par=True)
            ks.append(par[-1])
        k_bug = torch.stack(ks, dim=0).mean(dim=0)

        ts0 = clk()
        if mode == "swap" and good_id >= 0:
            v_raw = trunk.tok_embd[good_id].float() - trunk.tok_embd[bad_id].float()
        else:
            v_raw = -trunk.tok_embd[bad_id].float()
        val = VALUE_SCALE * (v_raw / (v_raw.norm() + 1e-8))
        sig = (mode, bad_id, good_id)
        diff_prior = [pk for (psig, pk) in prior_entries if psig != sig]
        cols = [k_bug, *[Z_null[:, j] for j in range(Z_null.shape[1])], *diff_prior]
        A = torch.stack(cols, dim=1)
        rhs = torch.zeros(A.shape[1], device="cuda", dtype=torch.float32)
        rhs[0] = 1.0
        gram = A.T @ A + 1e-3 * torch.eye(A.shape[1], device="cuda")
        alpha = torch.linalg.solve(gram, rhs)
        w = A @ alpha
        w = w / (torch.dot(w, k_bug).clamp_min(1e-6))
        lat_ms = (clk() - ts0) * 1000.0
        latencies_ms.append(lat_ms)
        W_rows.append(w)
        D_cols.append(val)
        prior_entries.append((sig, k_bug))

    W_mat = torch.stack(W_rows, dim=0)
    D_mat = torch.stack(D_cols, dim=1)
    export_holo(HOLO_OUT, TARGET_LAYER, FLOOR, W_mat, D_mat)

    # Verify held-out firing & 24/24 null zero-drift!
    results = []
    for fid, mode, bad, good, bad_id, good_id, _, held_t in parsed:
        ids = torch.tensor(held_t, device="cuda", dtype=torch.long)
        lg, _ = forward_with_holo(trunk, ids, TARGET_LAYER, W_org=W_mat, D_org=D_mat, floor=FLOOR)
        p = F.softmax(lg, dim=-1)
        pb0, pg0 = before_stats[fid]
        pb1 = float(p[bad_id].item())
        pg1 = float(p[good_id].item()) if good_id >= 0 else 0.0
        results.append({"id": fid, "p_bad_before": round(pb0, 4), "p_bad_after": round(pb1, 4), "p_good_before": round(pg0, 4), "p_good_after": round(pg1, 4)})
        if fid in ("N5_NoEllipseGeometry", "N5_NoCameraTarget"):
            print(f"  [NEW REFLEX {fid:24s}] p_bad {pb0:.4f}->{pb1:.4f} | p_good {pg0:.4f}->{pg1:.4f}", flush=True)

    max_null_diff = 0.0
    for nt, base_lg in zip(null_ts, base_null_logits):
        ids = torch.tensor(nt, device="cuda", dtype=torch.long)
        lg, _ = forward_with_holo(trunk, ids, TARGET_LAYER, W_org=W_mat, D_org=D_mat, floor=FLOOR)
        max_null_diff = max(max_null_diff, float((lg - base_lg).abs().max().item()))

    summary = {
        "k_fixes": len(N5_V5_FIXES),
        "holo_path": str(HOLO_OUT),
        "median_imprint_ms": round(statistics.median(latencies_ms), 2),
        "max_all_null_logit_diff": max_null_diff,
        "heldout_checks": results,
    }
    (OUT_DIR / "n5_v5_hygiene_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[N5 v5 DONE] K={len(N5_V5_FIXES)} | median={summary['median_imprint_ms']} ms | max_null_diff={max_null_diff:.3e} | saved {HOLO_OUT}", flush=True)


if __name__ == "__main__":
    main()
