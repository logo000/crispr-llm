#!/usr/bin/env python3
"""MEMBRAN v2 — Qwen4-HOLO4S Instant Null-Space Imprinter (M1.1)

Same-Target-Preserving Null-Space Gram solve + unit-calibrated logit shift
from frozen model.output + atomic H4S1 binary exporter + -O-safe CPU selftest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HOLO4S_MAGIC = b"H4S1"
HOLO4S_VERSION = 1
HOLO4S_HC = 4
HOLO4S_STREAM_DIM = 2048
HOLO4S_KEY_DIM = HOLO4S_HC * HOLO4S_STREAM_DIM  # 8192
HOLO4S_VAL_DIM = 2048
HOLO4S_MAX_K = 4096

FORBIDDEN_LEAK_TOKENS = (
    "blind_gate",
    "sealed_lcb",
    "val83",
    "val_83",
    "val.jsonl",
)

SPLIT_MANIFEST_JSON = Path("<membran>/data/taste_corpus_v1/split_100_manifest.json")
LCB_SEAL_MANIFEST = Path("<membran>/data/poc74_archive/brain_backup/sealed_lcb_v6/lcb_v6_seal_manifest.json")
DEFAULT_MODEL_PATH = "<home>/.cache/poc47_models/GSQ_RCO_Q2_K_XL/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"


def verify_approved_pack_provenance(
    spec_path: str | Path,
    spec: dict[str, Any],
    leak_audit_path: str | Path,
) -> dict[str, Any]:
    """Verify positive provenance chain against approved leak_audit.json BEFORE loading any matrices."""
    sp = Path(spec_path)
    lap = Path(leak_audit_path)
    require(sp.exists(), f"Missing spec file: {sp}")
    require(lap.exists(), f"Missing leak_audit.json: {lap}")
    require(SPLIT_MANIFEST_JSON.exists(), f"Missing split manifest: {SPLIT_MANIFEST_JSON}")
    require(LCB_SEAL_MANIFEST.exists(), f"Missing LCB seal manifest: {LCB_SEAL_MANIFEST}")

    la = json.loads(lap.read_text(encoding="utf-8"))
    la_sha = sha256_file(lap)
    require(la.get("status") == "PASS", f"leak_audit status is not PASS: {la.get('status')}")

    spec_sha = sha256_file(sp)
    outputs = la.get("outputs") or {}
    require(sp.name in outputs, f"Spec {sp.name} not listed in leak_audit.outputs")
    expected_spec_sha = str(outputs[sp.name].get("sha256") or "")
    require(spec_sha == expected_spec_sha, f"Spec SHA-256 mismatch: {spec_sha} vs leak_audit {expected_spec_sha}")

    prov = la.get("provenance") or {}
    split_sha = sha256_file(SPLIT_MANIFEST_JSON)
    require(prov.get("split_sha256") == split_sha, f"split_sha256 mismatch: {prov.get('split_sha256')} vs {split_sha}")

    lcb = prov.get("lcb") or {}
    lcb_seal_sha = sha256_file(LCB_SEAL_MANIFEST)
    require(lcb.get("seal_sha256") == lcb_seal_sha, f"LCB seal_sha256 mismatch: {lcb.get('seal_sha256')} vs {lcb_seal_sha}")
    require(bool(lcb.get("manifest_matches_report")), "LCB manifest_matches_report is not True")
    require(int(lcb.get("reported_train_overlaps", -1)) == 0, "LCB reported_train_overlaps != 0")

    # Collect ALL heldout IDs (both heldout_ids AND heldout[].test_id / heldout[].id)
    heldout_ids: set[str] = {str(x) for x in (spec.get("heldout_ids") or [])}
    for h in spec.get("heldout") or []:
        if isinstance(h, dict):
            if h.get("test_id"):
                heldout_ids.add(str(h["test_id"]))
            if h.get("id"):
                heldout_ids.add(str(h["id"]))
    for org in spec.get("organs") or []:
        for hid in org.get("heldout_ids") or []:
            heldout_ids.add(str(hid))

    # Build expected ordered capture ID list from spec (train_ids in organ order + null_ids)
    expected_train_ids: list[str] = []
    seen_train: set[str] = set()
    for org in spec.get("organs") or []:
        for tid in org.get("train_ids") or []:
            tstr = str(tid)
            require(tstr not in heldout_ids, f"Heldout leak into train_ids: {tstr}")
            if tstr not in seen_train:
                seen_train.add(tstr)
                expected_train_ids.append(tstr)

    expected_null_ids: list[str] = []
    seen_null: set[str] = set()
    for nid in spec.get("null_ids") or []:
        nstr = str(nid)
        require(nstr not in heldout_ids, f"Heldout leak into null_ids: {nstr}")
        require(nstr not in seen_train, f"Overlap between train_ids and null_ids: {nstr}")
        require(nstr not in seen_null, f"Duplicate null_id: {nstr}")
        seen_null.add(nstr)
        expected_null_ids.append(nstr)

    cap_spec = spec.get("capture") or {}
    if "n_train" in cap_spec:
        require(len(expected_train_ids) == int(cap_spec["n_train"]), f"n_train mismatch: {len(expected_train_ids)} vs {cap_spec['n_train']}")
    if "n_null" in cap_spec:
        require(len(expected_null_ids) == int(cap_spec["n_null"]), f"n_null mismatch: {len(expected_null_ids)} vs {cap_spec['n_null']}")
    if "n_test" in cap_spec and int(cap_spec["n_test"]) > 0:
        test_only = [h["test_id"] for h in (spec.get("heldout") or []) if isinstance(h, dict) and h.get("test_id")]
        require(len(test_only) == int(cap_spec["n_test"]), f"n_test mismatch: {len(test_only)} vs {cap_spec['n_test']}")

    return {
        "leak_audit_path": str(lap),
        "leak_audit_sha256": la_sha,
        "spec_sha256": spec_sha,
        "split_manifest_sha256": split_sha,
        "lcb_seal_sha256": lcb_seal_sha,
        "heldout_ids": heldout_ids,
        "expected_train_ids": expected_train_ids,
        "expected_null_ids": expected_null_ids,
        "expected_output_tokens": [int(t) for t in (spec.get("output_tokens") or [])],
        "expected_last_only": bool(cap_spec.get("last_only", True)),
    }


def require(cond: bool, msg: str) -> None:
    """-O-safe invariant check (never stripped by python -O)."""
    if not cond:
        raise RuntimeError(f"[HOLO4S-INVARIANT] {msg}")


def check_no_leak_str(value: str, label: str) -> None:
    low = value.lower()
    for tok in FORBIDDEN_LEAK_TOKENS:
        if tok in low:
            raise RuntimeError(f"[HOLO4S-LEAK-GUARD] Forbidden token '{tok}' in {label}: {value}")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_keys_per_stream(keys: np.ndarray) -> np.ndarray:
    """Per-stream unit L2-normalization: [N, 8192] -> [N, 4, 2048] unit-normed -> [N, 8192]."""
    arr = np.asarray(keys, dtype=np.float64)
    require(arr.ndim == 2 and arr.shape[1] == HOLO4S_KEY_DIM, f"Expected [N, 8192], got {arr.shape}")
    reshaped = arr.reshape(arr.shape[0], HOLO4S_HC, HOLO4S_STREAM_DIM)
    sq = np.sum(reshaped * reshaped, axis=2, keepdims=True)
    inv = 1.0 / np.sqrt(sq + 1e-12)
    return (reshaped * inv).reshape(arr.shape[0], HOLO4S_KEY_DIM)


def compute_unit_calibrated_delta(
    output_rows_map: dict[int, np.ndarray],
    bad_tok: int,
    good_tok: int,
    target_shift: float,
    max_norm: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute value delta d in R^2048 directly from frozen model.output rows."""
    require(bad_tok >= 0 or good_tok >= 0, "At least one of bad_tok or good_tok must be >= 0")
    require(target_shift > 0.0, f"target_shift must be > 0, got {target_shift}")

    if bad_tok >= 0 and good_tok >= 0:
        require(bad_tok in output_rows_map, f"Missing output row for bad_tok={bad_tok}")
        require(good_tok in output_rows_map, f"Missing output row for good_tok={good_tok}")
        u_bad = np.asarray(output_rows_map[bad_tok], dtype=np.float64)
        u_good = np.asarray(output_rows_map[good_tok], dtype=np.float64)
        v = u_good - u_bad
        v_sq = float(np.dot(v, v))
        require(v_sq > 1e-12, f"Degenerate u_good - u_bad for ({bad_tok}, {good_tok})")
        d = (target_shift / v_sq) * v
        mode = "contrastive"
    elif bad_tok >= 0:
        require(bad_tok in output_rows_map, f"Missing output row for bad_tok={bad_tok}")
        u_bad = np.asarray(output_rows_map[bad_tok], dtype=np.float64)
        v_sq = float(np.dot(u_bad, u_bad))
        require(v_sq > 1e-12, f"Degenerate u_bad for {bad_tok}")
        d = (-target_shift / v_sq) * u_bad
        mode = "suppress_only"
    else:
        require(good_tok in output_rows_map, f"Missing output row for good_tok={good_tok}")
        u_good = np.asarray(output_rows_map[good_tok], dtype=np.float64)
        v_sq = float(np.dot(u_good, u_good))
        require(v_sq > 1e-12, f"Degenerate u_good for {good_tok}")
        d = (target_shift / v_sq) * u_good
        mode = "boost_only"

    d_norm = float(np.linalg.norm(d))
    clamped = 0.0
    if max_norm > 0.0 and d_norm > max_norm:
        d = d * (max_norm / d_norm)
        d_norm = max_norm
        clamped = 1.0

    achieved_bad = float(np.dot(output_rows_map[bad_tok], d)) if bad_tok >= 0 else 0.0
    achieved_good = float(np.dot(output_rows_map[good_tok], d)) if good_tok >= 0 else 0.0
    achieved_margin = achieved_good - achieved_bad if (bad_tok >= 0 and good_tok >= 0) else (
        -achieved_bad if bad_tok >= 0 else achieved_good
    )
    return d.astype(np.float64), {
        "mode": mode,
        "d_norm": d_norm,
        "clamped": clamped,
        "achieved_bad_shift": achieved_bad,
        "achieved_good_shift": achieved_good,
        "achieved_target_shift": achieved_margin,
    }


def solve_same_target_preserving_gram(
    organ_pos_keys: list[np.ndarray],
    organ_target_groups: list[Any],
    z_null: np.ndarray,
    ridge: float = 1e-2,
    null_weight: float = 4.0,
    floor_margin_frac: float = 0.45,
    floor_abs_eps: float = 1e-3,
    floor_min: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Solve W_org [K, 8192] and hard floors [K] via Same-Target-Preserving Dual Gram Solve.

    For organ m with positive keys X_m and target group g_m:
      - Positive set P_m = X_m (target = 1.0, weight = 1.0)
      - Negative set N_m = Z_null U {X_j : g_j != g_m} (target = 0.0, weight = null_weight)
      - Same-target other organs {X_j : j != m and g_j == g_m} are EXCLUDED from N_m
        so they are never pushed to 0 (Same-Target-Preserving!).
    """
    K = len(organ_pos_keys)
    require(1 <= K <= HOLO4S_MAX_K, f"K={K} out of [1, {HOLO4S_MAX_K}]")
    require(len(organ_target_groups) == K, "organ_target_groups length mismatch")
    require(ridge > 0.0, f"ridge must be > 0, got {ridge}")
    require(null_weight > 0.0, f"null_weight must be > 0, got {null_weight}")

    z_norm = normalize_keys_per_stream(z_null) if z_null.size > 0 else np.zeros((0, HOLO4S_KEY_DIM), dtype=np.float64)
    pos_norm_list = [normalize_keys_per_stream(x) for x in organ_pos_keys]

    # Stack all keys once and precompute full Gram matrix G = A @ A.T in float64
    offsets: list[tuple[int, int]] = []
    blocks: list[np.ndarray] = []
    cur = 0
    for x in pos_norm_list:
        require(x.shape[0] >= 1, "Each organ must have at least 1 positive key")
        blocks.append(x)
        offsets.append((cur, cur + x.shape[0]))
        cur += x.shape[0]
    null_start = cur
    if z_norm.shape[0] > 0:
        blocks.append(z_norm)
        cur += z_norm.shape[0]
    A = np.vstack(blocks)  # [N_all, 8192]
    N_all = A.shape[0]
    G_full = A @ A.T  # [N_all, N_all]

    W_org = np.zeros((K, HOLO4S_KEY_DIM), dtype=np.float64)
    floors = np.zeros((K,), dtype=np.float64)
    stats: list[dict[str, Any]] = []

    sqrt_nw = float(np.sqrt(null_weight))

    # Group organs by target_group so organs in the same group share identical negative sets
    for m in range(K):
        g_m = organ_target_groups[m]
        p_lo, p_hi = offsets[m]
        pos_idx = np.arange(p_lo, p_hi, dtype=np.int64)

        neg_parts: list[np.ndarray] = []
        for j in range(K):
            if j == m:
                continue
            if organ_target_groups[j] != g_m:
                j_lo, j_hi = offsets[j]
                neg_parts.append(np.arange(j_lo, j_hi, dtype=np.int64))
        if z_norm.shape[0] > 0:
            neg_parts.append(np.arange(null_start, N_all, dtype=np.int64))

        neg_idx = np.concatenate(neg_parts) if neg_parts else np.zeros((0,), dtype=np.int64)
        sel_idx = np.concatenate([pos_idx, neg_idx])
        n_pos = pos_idx.shape[0]
        n_neg = neg_idx.shape[0]

        # Dual weighted ridge: min_w ||S (A_sel w - y)||^2 + ridge * ||w||^2
        # Solution: w = A_sel^T S (S G_sel S + ridge * I)^{-1} S y
        s_vec = np.ones((n_pos + n_neg,), dtype=np.float64)
        if n_neg > 0:
            s_vec[n_pos:] = sqrt_nw
        G_sub = G_full[np.ix_(sel_idx, sel_idx)]
        M = (G_sub * s_vec[:, None]) * s_vec[None, :]
        M[np.diag_indices_from(M)] += ridge

        rhs = np.zeros((n_pos + n_neg,), dtype=np.float64)
        rhs[:n_pos] = 1.0  # s_vec[:n_pos] == 1.0

        alpha = np.linalg.solve(M, rhs)
        coeffs = s_vec * alpha
        w = coeffs @ A[sel_idx]  # [8192]

        # Rescale w so mean positive score == 1.0 (exact unit-calibrated activation at trigger)
        pos_scores_raw = A[pos_idx] @ w
        mean_pos = float(np.mean(pos_scores_raw))
        require(mean_pos > 1e-6, f"Organ {m}: non-positive mean trigger score {mean_pos}")
        w = w / mean_pos

        pos_scores = A[pos_idx] @ w
        neg_scores = (A[neg_idx] @ w) if n_neg > 0 else np.array([-1.0], dtype=np.float64)
        null_scores = (z_norm @ w) if z_norm.shape[0] > 0 else np.array([-1.0], dtype=np.float64)

        pos_min = float(np.min(pos_scores))
        pos_mean = float(np.mean(pos_scores))
        neg_max = float(np.max(neg_scores))
        null_max = float(np.max(null_scores))

        # Calibrate hard floor strictly above neg_max (guarantees 0.00000000 bit-identity on Z_null & other-target triggers!)
        gap = pos_min - neg_max
        require(
            gap > floor_abs_eps,
            f"Organ {m}: trigger not separable from null/other-target set (pos_min={pos_min:.4f}, neg_max={neg_max:.4f})",
        )
        fl = max(floor_min, neg_max + max(floor_abs_eps, floor_margin_frac * gap))
        if fl >= pos_min:
            fl = neg_max + 0.5 * gap
        # Ensure strict f32 inequality after float32 cast (fl_f32 > max(f32_neg_scores))
        fl_f32 = float(np.float32(fl))
        while fl_f32 <= float(np.float32(neg_max)) + 1e-5 and fl_f32 < float(np.float32(pos_min)):
            fl_f32 = float(np.nextafter(np.float32(fl_f32), np.float32(np.inf)))
        require(fl_f32 > float(np.float32(neg_max)), f"Organ {m}: f32 floor {fl_f32} <= neg_max {neg_max}")
        require(fl_f32 < float(np.float32(pos_min)), f"Organ {m}: f32 floor {fl_f32} >= pos_min {pos_min}")

        W_org[m] = w
        floors[m] = fl_f32
        stats.append({
            "organ_idx": m,
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "pos_min": pos_min,
            "pos_mean": pos_mean,
            "neg_max": neg_max,
            "null_max": null_max,
            "floor": fl_f32,
            "margin_gap": gap,
            "w_norm": float(np.linalg.norm(w)),
        })

    return W_org, floors, stats


def write_h4s1_atomic(
    out_path: str | Path,
    floors: np.ndarray,
    phase_masks: np.ndarray,
    W_org: np.ndarray,
    D_org: np.ndarray,
    global_scale: float = 1.0,
) -> str:
    """Atomically write H4S1 binary compatible with membran_holo4s_load()."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    K = int(floors.shape[0])
    require(1 <= K <= HOLO4S_MAX_K, f"Invalid K={K}")
    require(phase_masks.shape == (K,), f"phase_masks shape {phase_masks.shape} != ({K},)")
    require(W_org.shape == (K, HOLO4S_KEY_DIM), f"W_org shape {W_org.shape}")
    require(D_org.shape == (K, HOLO4S_VAL_DIM), f"D_org shape {D_org.shape}")

    f_arr = np.ascontiguousarray(floors, dtype="<f4")
    p_arr = np.ascontiguousarray(phase_masks, dtype="<u4")
    w_arr = np.ascontiguousarray(W_org, dtype="<f4")
    d_arr = np.ascontiguousarray(D_org, dtype="<f4")

    require(np.all(np.isfinite(f_arr)), "Non-finite floors")
    require(np.all(np.isfinite(w_arr)), "Non-finite W_org")
    require(np.all(np.isfinite(d_arr)), "Non-finite D_org")

    header = struct.pack(
        "<4sIIIIf",
        HOLO4S_MAGIC,
        HOLO4S_VERSION,
        K,
        HOLO4S_KEY_DIM,
        HOLO4S_VAL_DIM,
        float(global_scale),
    )
    with open(tmp_p, "wb") as f:
        f.write(header)
        f.write(f_arr.tobytes())
        f.write(p_arr.tobytes())
        f.write(w_arr.tobytes())
        f.write(d_arr.tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, out_p)
    return sha256_file(out_p)


def read_h4s1(path: str | Path) -> dict[str, Any]:
    """Read and validate an H4S1 binary."""
    with open(path, "rb") as f:
        hdr = f.read(24)
        require(len(hdr) == 24, "Truncated H4S1 header")
        magic, ver, K, kd, vd, gscale = struct.unpack("<4sIIIIf", hdr)
        require(magic == HOLO4S_MAGIC, f"Bad magic {magic!r}")
        require(ver == HOLO4S_VERSION, f"Bad version {ver}")
        require(1 <= K <= HOLO4S_MAX_K, f"Bad K={K}")
        require(kd == HOLO4S_KEY_DIM and vd == HOLO4S_VAL_DIM, f"Bad dims ({kd}, {vd})")
        floors = np.frombuffer(f.read(K * 4), dtype="<f4").copy()
        pmasks = np.frombuffer(f.read(K * 4), dtype="<u4").copy()
        W_org = np.frombuffer(f.read(K * kd * 4), dtype="<f4").reshape(K, kd).copy()
        D_org = np.frombuffer(f.read(K * vd * 4), dtype="<f4").reshape(K, vd).copy()
        rem = f.read(1)
        require(len(rem) == 0, "Unexpected trailing bytes in H4S1")
    return {
        "K": K,
        "global_scale": gscale,
        "floors": floors,
        "phase_masks": pmasks,
        "W_org": W_org,
        "D_org": D_org,
    }


def simulate_holo4s_f32(
    h4s: dict[str, Any],
    raw_keys: np.ndarray,
    cur_val: np.ndarray,
    tok_phases: np.ndarray,
    mode: int = 1,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Exact CPU reference simulation of membran_holo4s.cu kernels in float32."""
    N = raw_keys.shape[0]
    K = h4s["K"]
    out = np.asarray(cur_val, dtype=np.float32).copy()
    per_org = np.zeros((K,), dtype=np.int64)
    if mode == 0:
        return out, 0, per_org

    norm_k = normalize_keys_per_stream(raw_keys).astype(np.float32)
    W = h4s["W_org"]
    D = h4s["D_org"]
    fl = h4s["floors"]
    pm = h4s["phase_masks"]
    gscale = np.float32(h4s["global_scale"])

    total_fires = 0
    for t in range(N):
        if mode == 2 and t != N - 1:
            continue
        pbit = int(tok_phases[0] if mode == 2 else tok_phases[t])
        delta = np.zeros((HOLO4S_VAL_DIM,), dtype=np.float32)
        any_fire = False
        for k in range(K):
            if mode in (1, 2) and (int(pm[k]) & pbit) == 0:
                continue
            sc = float(np.dot(norm_k[t], W[k]))
            if sc > float(fl[k]):
                act = np.float32(min(sc, 1.5)) * gscale
                delta += act * D[k]
                any_fire = True
                per_org[k] += 1
                total_fires += 1
        if any_fire:
            out[t] = out[t] + delta
    return out, total_fires, per_org


def run_imprint_from_spec(
    spec_path: str,
    keys_meta_path: str,
    output_rows_meta_path: str,
    out_h4s_path: str,
    report_json_path: str,
    leak_audit_path: str,
    manifest_tsv_path: str,
    ridge: float,
    null_weight: float,
    floor_margin_frac: float,
    floor_min: float,
    max_d_norm: float,
    global_scale: float,
) -> dict[str, Any]:
    check_no_leak_str(spec_path, "spec_path")
    check_no_leak_str(keys_meta_path, "keys_meta_path")

    t0 = time.perf_counter()
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    la_p = leak_audit_path or str(Path(spec_path).parent / "leak_audit.json")
    prov = verify_approved_pack_provenance(spec_path, spec, la_p)

    with open(keys_meta_path, "r", encoding="utf-8") as f:
        kmeta = json.load(f)
    with open(output_rows_meta_path, "r", encoding="utf-8") as f:
        ometa = json.load(f)

    # Verify metadata & exact 1-to-1 row layout BEFORE loading matrices!
    require(
        kmeta.get("model_path") == DEFAULT_MODEL_PATH and ometa.get("model_path") == DEFAULT_MODEL_PATH,
        f"Model path mismatch vs bound Q2_K_XL: keys={kmeta.get('model_path')} out={ometa.get('model_path')}",
    )
    if prov["expected_output_tokens"]:
        actual_otoks = [int(t) for t in (ometa.get("token_ids") or [])]
        require(
            actual_otoks == prov["expected_output_tokens"],
            f"output_rows token_ids mismatch vs spec.output_tokens ({len(actual_otoks)} vs {len(prov['expected_output_tokens'])})",
        )

    recs = kmeta.get("records") or []
    expected_ids = prov["expected_train_ids"] + prov["expected_null_ids"]
    if prov["expected_last_only"]:
        require(bool(kmeta.get("last_only", False)), "Expected capture_meta.last_only == True")
        require(len(recs) == len(expected_ids), f"capture_meta row count {len(recs)} != expected {len(expected_ids)}")
        require(int(kmeta["total_keys"]) == len(recs), f"total_keys {kmeta['total_keys']} != {len(recs)}")

    # Optional pre-load verification of exported capture TSV + prompt bytes
    manifest_tsv_sha = ""
    if manifest_tsv_path:
        mp = Path(manifest_tsv_path)
        require(mp.exists(), f"Missing manifest TSV: {mp}")
        manifest_tsv_sha = sha256_file(mp)
        tsv_ids: list[str] = []
        for raw_ln in mp.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip() or raw_ln.startswith("#"):
                continue
            parts = raw_ln.split("\t")
            require(len(parts) >= 2 and Path(parts[1]).exists() and Path(parts[1]).stat().st_size > 0, f"Invalid TSV row: {raw_ln[:80]}")
            tsv_ids.append(parts[0])
        require(tsv_ids == expected_ids, f"manifest TSV ID order mismatch ({len(tsv_ids)} vs {len(expected_ids)})")

    id_to_slice: dict[str, tuple[int, int]] = {}
    heldout_ids = prov["heldout_ids"]
    for idx, rec in enumerate(recs):
        rid = str(rec["id"])
        off = int(rec["offset"])
        cnt = int(rec["count"])
        require(rid not in heldout_ids, f"Heldout ID present in capture_meta: {rid}")
        require(rid not in id_to_slice, f"Duplicate record id in capture_meta: {rid}")
        if prov["expected_last_only"]:
            require(rid == expected_ids[idx], f"capture_meta order mismatch at row {idx}: {rid} != {expected_ids[idx]}")
            require(off == idx and cnt == 1, f"capture_meta last_only offset/count invalid at row {idx}: off={off} cnt={cnt}")
        id_to_slice[rid] = (off, off + cnt)

    keys_bin_path = Path(kmeta["keys_binary"])
    orows_bin_path = Path(ometa["binary_path"])
    require(keys_bin_path.exists() and orows_bin_path.exists(), "Missing keys or output_rows binary")
    keys_bin_sha = sha256_file(keys_bin_path)
    orows_bin_sha = sha256_file(orows_bin_path)

    total_keys = int(kmeta["total_keys"])
    require(
        keys_bin_path.stat().st_size == total_keys * HOLO4S_KEY_DIM * 4,
        f"keys_binary size mismatch vs total_keys={total_keys}",
    )
    keys_all = np.fromfile(keys_bin_path, dtype="<f4").reshape(total_keys, HOLO4S_KEY_DIM)

    n_otoks = int(ometa["n_tokens"])
    val_dim = int(ometa["val_dim"])
    require(val_dim == HOLO4S_VAL_DIM, f"Expected val_dim=2048, got {val_dim}")
    require(
        orows_bin_path.stat().st_size == n_otoks * HOLO4S_VAL_DIM * 4,
        f"output_rows size mismatch vs n_tokens={n_otoks}",
    )
    orows = np.fromfile(orows_bin_path, dtype="<f4").reshape(n_otoks, HOLO4S_VAL_DIM)
    output_rows_map = {int(tid): orows[i] for i, tid in enumerate(ometa["token_ids"])}

    organs_spec = spec["organs"]
    null_ids = prov["expected_null_ids"]
    require(len(organs_spec) >= 1, "spec.organs must be non-empty")

    z_blocks = []
    null_id_set: set[str] = set()
    for nid in null_ids:
        require(nid in id_to_slice, f"Missing null_id '{nid}' in capture_meta")
        null_id_set.add(nid)
        lo, hi = id_to_slice[nid]
        z_blocks.append(keys_all[lo:hi])
    z_null = np.vstack(z_blocks) if z_blocks else np.zeros((0, HOLO4S_KEY_DIM), dtype=np.float32)

    organ_pos_keys: list[np.ndarray] = []
    organ_target_groups: list[Any] = []
    phase_masks: list[int] = []
    D_org = np.zeros((len(organs_spec), HOLO4S_VAL_DIM), dtype=np.float64)
    delta_stats: list[dict[str, Any]] = []

    train_id_set: set[str] = set()
    for idx, org in enumerate(organs_spec):
        pos_ids = [str(x) for x in org["train_ids"]]
        require(len(pos_ids) >= 1, f"Organ {idx} has no train_ids")
        p_blocks = []
        for pid in pos_ids:
            require(pid not in heldout_ids, f"Held-out leak into train_ids: {pid}")
            require(pid not in null_id_set, f"Overlap between train_ids and null_ids: {pid}")
            require(pid in id_to_slice, f"Missing train_id '{pid}' in capture_meta")
            train_id_set.add(pid)
            lo, hi = id_to_slice[pid]
            p_blocks.append(keys_all[lo:hi])
        organ_pos_keys.append(np.vstack(p_blocks))

        bad_tok = int(org.get("bad_tok", -1))
        good_tok = int(org.get("good_tok", -1))
        pmask = int(org.get("phase_mask", 3))
        tshift = float(org.get("target_logit_shift", 12.0))
        tgroup = org.get("target_group", (bad_tok, good_tok, pmask))
        organ_target_groups.append(tgroup)
        phase_masks.append(pmask)

        d_vec, d_info = compute_unit_calibrated_delta(
            output_rows_map=output_rows_map,
            bad_tok=bad_tok,
            good_tok=good_tok,
            target_shift=tshift,
            max_norm=max_d_norm,
        )
        D_org[idx] = d_vec
        delta_stats.append({"organ_id": org.get("id", f"organ_{idx}"), **d_info})

    t_solve_0 = time.perf_counter()
    W_org, floors, solve_stats = solve_same_target_preserving_gram(
        organ_pos_keys=organ_pos_keys,
        organ_target_groups=organ_target_groups,
        z_null=z_null,
        ridge=ridge,
        null_weight=null_weight,
        floor_margin_frac=floor_margin_frac,
        floor_min=floor_min,
    )
    solve_ms = (time.perf_counter() - t_solve_0) * 1000.0
    ms_per_fix = solve_ms / len(organs_spec)

    h4s_sha = write_h4s1_atomic(
        out_path=out_h4s_path,
        floors=floors,
        phase_masks=np.asarray(phase_masks, dtype=np.uint32),
        W_org=W_org,
        D_org=D_org,
        global_scale=global_scale,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    report = {
        "artifact_id": "qwen4_holo4s_imprint_report",
        "provenance": {
            "model_path": kmeta["model_path"],
            "spec_path": spec_path,
            "spec_sha256": prov["spec_sha256"],
            "leak_audit_path": prov["leak_audit_path"],
            "leak_audit_sha256": prov["leak_audit_sha256"],
            "split_manifest_sha256": prov["split_manifest_sha256"],
            "lcb_seal_sha256": prov["lcb_seal_sha256"],
            "manifest_tsv_sha256": manifest_tsv_sha,
            "keys_binary": str(keys_bin_path),
            "keys_bin_sha256": keys_bin_sha,
            "output_rows_binary": str(orows_bin_path),
            "output_rows_bin_sha256": orows_bin_sha,
            "n_train_ids": len(train_id_set),
            "n_null_ids": len(null_id_set),
            "n_heldout_ids_excluded": len(heldout_ids),
            "exact_last_only_order_verified": prov["expected_last_only"],
            "zero_heldout_overlap": True,
            "positive_leak_audit_verified": True,
        },
        "h4s_path": out_h4s_path,
        "h4s_sha256": h4s_sha,
        "K": len(organs_spec),
        "n_null_keys": int(z_null.shape[0]),
        "ridge": ridge,
        "null_weight": null_weight,
        "global_scale": global_scale,
        "solve_ms": round(solve_ms, 3),
        "ms_per_fix": round(ms_per_fix, 3),
        "total_ms": round(total_ms, 3),
        "organs": [
            {**solve_stats[i], **delta_stats[i]} for i in range(len(organs_spec))
        ],
    }
    rep_p = Path(report_json_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = rep_p.with_suffix(rep_p.suffix + ".tmp")
    with open(tmp_r, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_r, rep_p)
    return report


def run_self_test_cpu(out_dir: str) -> dict[str, Any]:
    """Comprehensive -O-safe CPU self-test for imprint_holo4s.py."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    K = 16
    n_train_per_org = 3
    n_null = 64

    # Divergent per-stream scales mimicking Qwen4 L39 res_hc
    stream_scales = np.array([15.0, 28.0, 42.0, 60.0], dtype=np.float64)

    def make_raw_key(base_dir: np.ndarray, noise_std: float) -> np.ndarray:
        k = base_dir + rng.normal(0.0, noise_std, size=(HOLO4S_HC, HOLO4S_STREAM_DIM))
        k = k * stream_scales[:, None]
        return k.reshape(HOLO4S_KEY_DIM)

    # Create K distinct organ base directions + 64 null directions
    base_dirs = rng.normal(0.0, 1.0, size=(K, HOLO4S_HC, HOLO4S_STREAM_DIM))
    organ_pos_keys: list[np.ndarray] = []
    heldout_keys: list[np.ndarray] = []
    for m in range(K):
        tr = np.stack([make_raw_key(base_dirs[m], 0.15) for _ in range(n_train_per_org)], axis=0)
        ho = make_raw_key(base_dirs[m], 0.18)
        organ_pos_keys.append(tr)
        heldout_keys.append(ho)

    z_null = np.stack(
        [make_raw_key(rng.normal(0.0, 1.0, size=(HOLO4S_HC, HOLO4S_STREAM_DIM)), 0.0) for _ in range(n_null)],
        axis=0,
    )

    # Organs 0 and 1 share the same target group to test Same-Target-Preserving solve!
    # Organ 14 is suppress-only (phase_mask=2 post_think), Organ 15 is boost-only (phase_mask=1 in_think).
    output_rows_map = {tid: rng.normal(0.0, 0.5, size=(HOLO4S_VAL_DIM,)) for tid in range(100, 140)}
    target_groups: list[Any] = []
    phase_masks = np.full((K,), 3, dtype=np.uint32)
    D_org = np.zeros((K, HOLO4S_VAL_DIM), dtype=np.float64)
    organ_specs: list[tuple[int, int, float]] = []

    for m in range(K):
        if m in (0, 1):
            bad_tok, good_tok, shift = 100, 101, 12.0
            tgroup = (100, 101, 3)
        elif m == 14:
            bad_tok, good_tok, shift = 130, -1, 15.0
            phase_masks[m] = 2  # post_think only
            tgroup = (130, -1, 2)
        elif m == 15:
            bad_tok, good_tok, shift = -1, 131, 10.0
            phase_masks[m] = 1  # in_think only
            tgroup = (-1, 131, 1)
        else:
            bad_tok, good_tok, shift = 100 + 2 * m, 101 + 2 * m, 12.0
            tgroup = (bad_tok, good_tok, 3)
        target_groups.append(tgroup)
        organ_specs.append((bad_tok, good_tok, shift))
        d_vec, d_info = compute_unit_calibrated_delta(output_rows_map, bad_tok, good_tok, shift)
        require(
            abs(d_info["achieved_target_shift"] - shift) < 1e-6,
            f"Organ {m}: calibration error {d_info['achieved_target_shift']} vs {shift}",
        )
        D_org[m] = d_vec

    # Measure imprint speed
    t0 = time.perf_counter()
    W_org, floors, solve_stats = solve_same_target_preserving_gram(
        organ_pos_keys=organ_pos_keys,
        organ_target_groups=target_groups,
        z_null=z_null,
        ridge=1e-2,
        null_weight=4.0,
        floor_margin_frac=0.45,
        floor_min=0.25,
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_fix = solve_ms / K

    # Export and re-read H4S1 binary
    h4s_path = out_p / "selftest_k16.h4s"
    h4s_sha = write_h4s1_atomic(h4s_path, floors, phase_masks, W_org, D_org, global_scale=1.0)
    h4s = read_h4s1(h4s_path)
    require(h4s["K"] == K, "Reloaded K mismatch")

    # 1. Exact 0.00000000 bit-identity on all 64 Z_null controls
    cur_null = rng.normal(0.0, 1.0, size=(n_null, HOLO4S_VAL_DIM)).astype(np.float32)
    phases_all = np.full((n_null,), 3, dtype=np.uint32)
    out_null, fires_null, _ = simulate_holo4s_f32(h4s, z_null, cur_null, phases_all, mode=1)
    null_max_diff = float(np.max(np.abs(out_null - cur_null)))
    require(fires_null == 0, f"Expected 0 fires on Z_null, got {fires_null}")
    require(null_max_diff == 0.0, f"Expected 0.0 bit-identity on Z_null, got {null_max_diff}")

    # 2. 100% firing & exact unit-calibrated shift on all K held-out noisy prefixes
    ho_arr = np.stack(heldout_keys, axis=0)
    cur_ho = rng.normal(0.0, 1.0, size=(K, HOLO4S_VAL_DIM)).astype(np.float32)
    ho_phases = phase_masks.copy()
    out_ho, fires_ho, per_org_ho = simulate_holo4s_f32(h4s, ho_arr, cur_ho, ho_phases, mode=1)
    require(fires_ho == K, f"Expected exactly {K} fires on held-out triggers, got {fires_ho}")
    require(bool(np.all(per_org_ho == 1)), f"Expected 1 fire per organ on held-out, got {per_org_ho.tolist()}")

    max_shift_err = 0.0
    for m in range(K):
        bad_tok, good_tok, target_shift = organ_specs[m]
        delta_h = (out_ho[m] - cur_ho[m]).astype(np.float64)
        # Check achieved logit shift relative to actual activation score
        norm_ho = normalize_keys_per_stream(ho_arr[m : m + 1])[0].astype(np.float32)
        act_m = float(min(float(np.dot(norm_ho, h4s["W_org"][m])), 1.5))
        expected_shift = act_m * target_shift
        if bad_tok >= 0 and good_tok >= 0:
            actual_shift = float(np.dot(output_rows_map[good_tok] - output_rows_map[bad_tok], delta_h))
        elif bad_tok >= 0:
            actual_shift = float(-np.dot(output_rows_map[bad_tok], delta_h))
        else:
            actual_shift = float(np.dot(output_rows_map[good_tok], delta_h))
        err = abs(actual_shift - expected_shift)
        max_shift_err = max(max_shift_err, err)
        require(err < 1e-3, f"Organ {m}: shift err {err:.4e} (actual={actual_shift:.4f} expected={expected_shift:.4f})")

    # 3. Phase-mask blocking test: organ 14 (post_think=2) blocked when phase=1; organ 15 (in_think=1) blocked when phase=2
    test_phase_k = np.stack([heldout_keys[14], heldout_keys[15]], axis=0)
    cur_ph = rng.normal(0.0, 1.0, size=(2, HOLO4S_VAL_DIM)).astype(np.float32)
    out_ph, fires_ph, _ = simulate_holo4s_f32(h4s, test_phase_k, cur_ph, np.array([1, 2], dtype=np.uint32), mode=1)
    require(fires_ph == 0 and float(np.max(np.abs(out_ph - cur_ph))) == 0.0, "Phase blocking failed")

    # 4. Positive provenance verification on BOTH approved real H1 & H2 packs (0 GPU, 0 mixed val reads!)
    pack_dir = Path("<membran>/data/qwen4_holo4s_v1")
    la_path = pack_dir / "leak_audit.json"
    h1_path = pack_dir / "fact_api_reflexes_k16.json"
    h2_path = pack_dir / "think_loop_imprint_train_only.json"
    h1_prov = verify_approved_pack_provenance(h1_path, json.loads(h1_path.read_text(encoding="utf-8")), la_path)
    h2_prov = verify_approved_pack_provenance(h2_path, json.loads(h2_path.read_text(encoding="utf-8")), la_path)
    require(
        len(h1_prov["expected_train_ids"]) + len(h1_prov["expected_null_ids"]) == 112
        and len(h1_prov["expected_output_tokens"]) == 22
        and len(h1_prov["heldout_ids"]) >= 16,
        "H1 approved pack counts mismatch",
    )
    require(
        len(h2_prov["expected_train_ids"]) + len(h2_prov["expected_null_ids"]) == 148
        and len(h2_prov["expected_output_tokens"]) == 31,
        "H2 approved pack counts mismatch",
    )

    # 5. Same-Target-Preserving check: organ 0 key is NOT penalized by organ 1 and vice versa
    require(solve_stats[0]["n_neg"] == n_null + (K - 2) * n_train_per_org, "Same-target organ was wrongly placed in neg set")
    require(solve_stats[1]["n_neg"] == n_null + (K - 2) * n_train_per_org, "Same-target organ was wrongly placed in neg set")

    report = {
        "artifact_id": "qwen4_holo4s_imprint_cpu_selftest",
        "verdict": "PASS",
        "K": K,
        "n_null": n_null,
        "solve_ms": round(solve_ms, 3),
        "ms_per_fix": round(ms_per_fix, 3),
        "h4s_path": str(h4s_path),
        "h4s_sha256": h4s_sha,
        "null_fires": int(fires_null),
        "null_max_abs_diff": null_max_diff,
        "heldout_fires": int(fires_ho),
        "heldout_max_shift_err": max_shift_err,
        "phase_block_fires": int(fires_ph),
        "same_target_preserving_verified": True,
        "approved_h1_pack_verified": {
            "spec_sha256": h1_prov["spec_sha256"],
            "n_rows": len(h1_prov["expected_train_ids"]) + len(h1_prov["expected_null_ids"]),
            "n_output_tokens": len(h1_prov["expected_output_tokens"]),
            "n_heldout_ids": len(h1_prov["heldout_ids"]),
        },
        "approved_h2_pack_verified": {
            "spec_sha256": h2_prov["spec_sha256"],
            "n_rows": len(h2_prov["expected_train_ids"]) + len(h2_prov["expected_null_ids"]),
            "n_output_tokens": len(h2_prov["expected_output_tokens"]),
        },
        "leak_audit_sha256": h1_prov["leak_audit_sha256"],
        "split_manifest_sha256": h1_prov["split_manifest_sha256"],
        "lcb_seal_sha256": h1_prov["lcb_seal_sha256"],
    }
    rep_path = out_p / "imprint_holo4s_cpu_selftest_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"PASS imprint_holo4s CPU selftest: K={K} solve={solve_ms:.2f}ms ({ms_per_fix:.2f}ms/fix) "
        f"null_diff={null_max_diff:.8f} null_fires={fires_null} heldout_fires={fires_ho}/{K} "
        f"max_shift_err={max_shift_err:.3e} phase_block=PASS leak_guard=PASS"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-HOLO4S Instant Null-Space Imprinter")
    ap.add_argument("--self-test-cpu", action="store_true", help="Run -O-safe CPU self-test")
    ap.add_argument("--out-dir", type=str, default="<membran>/state/qwen4_holo4s_imprint_selftest")
    ap.add_argument("--spec", type=str, default="", help="Imprint spec JSON path")
    ap.add_argument("--keys-meta", type=str, default="", help="capture_meta.json from qwen4_holo4s_tool capture")
    ap.add_argument("--output-rows-meta", type=str, default="", help="output_rows_meta.json from qwen4_holo4s_tool capture")
    ap.add_argument("--leak-audit", type=str, default="", help="Approved leak_audit.json path")
    ap.add_argument("--manifest-tsv", type=str, default="", help="Optional capture manifest TSV to verify row order & prompt bytes")
    ap.add_argument("--out-h4s", type=str, default="", help="Output H4S1 binary path")
    ap.add_argument("--report-json", type=str, default="", help="Output imprint report JSON path")
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--null-weight", type=float, default=4.0)
    ap.add_argument("--floor-margin-frac", type=float, default=0.45)
    ap.add_argument("--floor-min", type=float, default=0.25)
    ap.add_argument("--max-d-norm", type=float, default=0.0)
    ap.add_argument("--global-scale", type=float, default=1.0)
    args = ap.parse_args()

    if args.self_test_cpu:
        run_self_test_cpu(args.out_dir)
        return 0

    require(
        bool(args.spec and args.keys_meta and args.output_rows_meta and args.out_h4s),
        "Must provide --spec, --keys-meta, --output-rows-meta, and --out-h4s (or --self-test-cpu)",
    )
    rep_p = args.report_json or str(Path(args.out_h4s).with_suffix(".report.json"))
    rep = run_imprint_from_spec(
        spec_path=args.spec,
        keys_meta_path=args.keys_meta,
        output_rows_meta_path=args.output_rows_meta,
        out_h4s_path=args.out_h4s,
        report_json_path=rep_p,
        leak_audit_path=args.leak_audit,
        manifest_tsv_path=args.manifest_tsv,
        ridge=args.ridge,
        null_weight=args.null_weight,
        floor_margin_frac=args.floor_margin_frac,
        floor_min=args.floor_min,
        max_d_norm=args.max_d_norm,
        global_scale=args.global_scale,
    )
    print(
        f"IMPRINT OK: K={rep['K']} solve={rep['solve_ms']}ms ({rep['ms_per_fix']}ms/fix) "
        f"h4s={rep['h4s_path']} sha256={rep['h4s_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
