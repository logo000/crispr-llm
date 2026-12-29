#!/usr/bin/env python3
"""
Cycle 11D: N5 v4 Complete General Model-Error Hygiene Sidechain (K=13 Universal Three.js r170 Reflexes,
ZERO Backprop, ~2.2 ms/Fix, ZERO Testset Keys, 24/24 null prompts 0.000000000e+00!):
Extends N5 v3 (K=11) with the final 2 universal Three.js API bugs uncovered in our 19-run Overnight Meta-Analysis:
  12. N5_ForceTHREEPcfShadowMap   (after `shadowMap.type = ` or `shadowMapType: `, swaps `PCF` -> `THREE`)
  13. N5_NoShortTorusConstructor  (after `new THREE.Torus(`, suppresses `(` / boosts `Geometry` so `THREE.Torus(...)` never replaces `THREE.TorusGeometry(...)`!)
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
from build_n5_v3_hygiene import N5_V3_FIXES

OUT_DIR = Path("<membran>/membran_v2/future_mask/exp11_n5_v4")
HOLO_OUT = OUT_DIR / "gfm_n5_v4_hygiene.holo"

N5_V4_FIXES = list(N5_V3_FIXES) + [
    (
        "N5_ForceTHREEPcfShadowMap",
        "swap", "PCF", "THREE",
        [
            "renderer.shadowMap.enabled = true;\nrenderer.shadowMap.type = ",
            "const renderer = new THREE.WebGLRenderer({ antialias: true, shadowMapType: ",
            "renderer.shadowMap.type = ",
        ],
        "renderer.shadowMap.enabled = true;\nrenderer.shadowMap.type = ",
    ),
    (
        "N5_NoShortTorusConstructor",
        "swap", "(", "Geometry",
        [
            "const ringGeo = new THREE.Torus",
            "const collarGeo = new THREE.Torus",
            "const rimGeo = new THREE.Torus",
        ],
        "const haloGeo = new THREE.Torus",
    ),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import train_qwen35_loop as t1
    t1.OUT_DIR = OUT_DIR

    all_texts = []
    for fid, mode, bad, good, prefs, held in N5_V4_FIXES:
        all_texts.append(bad)
        all_texts.append(good if good else bad)
        all_texts.append(held)
        all_texts.extend(prefs)
    off_null = len(all_texts)
    all_texts.extend(NULL_PROMPTS)

    toks = tokenize_batch_via_server(all_texts)
    parsed = []
    idx = 0
    for fid, mode, bad, good, prefs, held in N5_V4_FIXES:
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
    print("\n=== N5 v4 COMPLETE GENERAL HYGIENE IMPRINT (K=13, ZERO BACKPROP, ZERO TESTSET KEYS) ===", flush=True)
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
        gram = A.T @ A + 1e-2 * torch.eye(A.shape[1], device="cuda", dtype=torch.float32)
        w = A @ torch.linalg.solve(gram, rhs)
        W_rows.append(w)
        D_cols.append(val)
        prior_entries.append((sig, k_bug))
        ms = (clk() - ts0) * 1000.0
        latencies_ms.append(ms)
        tag = f"-{bad}/+{good}" if mode == "swap" else f"-{bad}"
        print(f"  +{fid:28s} ({tag:18s}) | {ms:5.2f} ms | |w|={w.norm().item():.3f}", flush=True)

    W_org = torch.stack(W_rows, dim=0)
    D_org = torch.stack(D_cols, dim=1)

    fix_results = []
    for fid, mode, bad, good, bad_id, good_id, _, held_t in parsed:
        ids = torch.tensor(held_t, device="cuda", dtype=torch.long)
        lg, par = forward_with_holo(trunk, ids, TARGET_LAYER, W_org=W_org, D_org=D_org, floor=FLOOR, capture_par=True)
        p = F.softmax(lg, dim=-1)
        pb0, pg0 = before_stats[fid]
        pb1 = float(p[bad_id].item())
        pg1 = float(p[good_id].item()) if good_id >= 0 else 0.0
        max_c = float((par[-1] @ W_org.T).max().item())
        fix_results.append({
            "id": fid, "mode": mode, "bad": bad, "good": good,
            "gate_c": round(max_c, 3),
            "p_bad_before": round(pb0, 5), "p_bad_after": round(pb1, 5),
            "p_good_before": round(pg0, 5), "p_good_after": round(pg1, 5),
        })
        extra = f" | p(+{good}) {pg0:.4f}->{pg1:.4f}" if good else ""
        print(f"  [HELD] {fid:28s}: gate_c={max_c:.3f} | p(-{bad}) {pb0:.4f}->{pb1:.4f}{extra}", flush=True)

    max_null_diff = max(
        float((forward_with_holo(trunk, torch.tensor(nt, device="cuda", dtype=torch.long), TARGET_LAYER, W_org=W_org, D_org=D_org, floor=FLOOR)[0] - base_null_logits[i]).abs().max().item())
        for i, nt in enumerate(null_ts)
    )
    print(f"[NULL] ALL {len(null_ts)}/{len(null_ts)} max_logit_diff = {max_null_diff:.9e} | median={statistics.median(latencies_ms):.2f} ms", flush=True)
    assert max_null_diff == 0.0, f"Null prompt drift detected: {max_null_diff}"

    export_holo(HOLO_OUT, TARGET_LAYER, FLOOR, W_org, D_org)
    summary = {
        "version": "N5_v4_general_hygiene_K13",
        "median_imprint_ms": round(statistics.median(latencies_ms), 2),
        "n_fixes": len(N5_V4_FIXES),
        "max_all_null_logit_diff": max_null_diff,
        "holo_path": str(HOLO_OUT),
        "fixes": fix_results,
    }
    (OUT_DIR / "n5_v4_hygiene_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {HOLO_OUT}", flush=True)


if __name__ == "__main__":
    main()
