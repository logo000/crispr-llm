#!/usr/bin/env python3
"""
N1 + GFM-0.2 Mathematical Audit, Binary Export (GFM1), and Native Qwen3.5 Parity Verification.
  - Zero Backprop, Zero Loss, Zero Optimizer!
  - Direct complex local operator imprinting: dK = eta * g * y * x^H / (eps + ||x||^2)
  - Exact 1,536-byte persistent material (768 B complex128 M[3,4,4] + 768 B complex128 R[3,4,4])
  - Verifies: 10,000 unseen superpositions, non-commutativity, G^-1 != G^H, adjoint < 1e-12,
    all 4 causal relation ablations, AND 3/3 0.000000e+00 bit-identity + us/token latency
    natively in llama-server on Qwen3.5-4B-MTP-Q8_0 (--spec-type draft-mtp)!
"""
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
from eval_s3_holo import chat, start_server, stop_server

DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
OUT_DIR = Path("<membran>/membran_v2/qwen35_gfm")
GFM_FILE = OUT_DIR / "gfm_n1_null.gfm"
TELEMETRY_LOG = OUT_DIR / "n1_telemetry.jsonl"
N_EMBD = 2560
N_CTRL = 3
D_CPLX = 4


def imprint_operator(basis_x: list[np.ndarray], basis_y: list[np.ndarray], eta: float = 1.0, eps: float = 0.0) -> np.ndarray:
    """Exact GFM-0.2 direct local imprinting rule: dK = eta * g * y * x^H / (eps + ||x||^2)."""
    K = np.zeros((D_CPLX, D_CPLX), dtype=np.complex128)
    for x, y in zip(basis_x, basis_y):
        x = x.astype(np.complex128)
        y = y.astype(np.complex128)
        denom = eps + float(np.vdot(x, x).real)
        K += eta * np.outer(y, x.conj()) / denom
    return K


def build_gfm02_material() -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct exact 1,536-byte persistent complex128 material (M: 768 B, R: 768 B) + full audit."""
    I4 = np.eye(D_CPLX, dtype=np.complex128)
    basis_e = [I4[:, i] for i in range(D_CPLX)]

    # Three non-commuting unitary 4x4 target laws constructed purely from 4 basis exposures each
    # G0: Neutral identity/phase law
    U0 = np.diag([1.0 + 0j, np.exp(0.1j), np.exp(-0.1j), 1.0 + 0j])
    # G1: Non-commuting cyclic shift + complex phase (Loop-break / mode shift)
    U1 = np.array([
        [0, 1j, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1j],
        [1, 0, 0, 0],
    ], dtype=np.complex128)
    # G2: Non-commuting block-Hadamard / phase rotation (Pull / knowledge request)
    s2 = 1.0 / math.sqrt(2.0)
    U2 = np.array([
        [s2,  s2 * 1j, 0,       0],
        [s2 * 1j, s2,  0,       0],
        [0,   0,       s2,     -s2],
        [0,   0,       s2,      s2],
    ], dtype=np.complex128)

    M = np.zeros((N_CTRL, D_CPLX, D_CPLX), dtype=np.complex128)
    for k, U in enumerate([U0, U1, U2]):
        M[k] = imprint_operator(basis_e, [U @ e for e in basis_e])

    # Generalization check on 10,000 unseen complex superpositions
    rng = np.random.default_rng(20261201)
    X_test = rng.normal(size=(D_CPLX, 10000)) + 1j * rng.normal(size=(D_CPLX, 10000))
    X_test /= np.linalg.norm(X_test, axis=0, keepdims=True)
    max_superpos_err = max(
        float(np.max(np.linalg.norm(M[k] @ X_test - U @ X_test, axis=0)))
        for k, U in enumerate([U0, U1, U2])
    )

    # Non-commutativity check
    comm_12 = float(np.linalg.norm(M[1] @ M[2] - M[2] @ M[1], ord="fro"))
    comm_01 = float(np.linalg.norm(M[0] @ M[1] - M[1] @ M[0], ord="fro"))

    # Continuous mix G(c) = sum c_k M[k]: prove G^-1 != G^H and exact adjoint <Gx, y> = <x, G^H y>
    c_mix = np.array([0.5, 0.35, 0.45], dtype=np.float64)
    G_mix = c_mix[0] * M[0] + c_mix[1] * M[1] + c_mix[2] * M[2]
    inv_vs_adj = float(np.linalg.norm(np.linalg.inv(G_mix) - G_mix.conj().T, ord="fro"))
    max_adj_err = 0.0
    for _ in range(100):
        vx = rng.normal(size=D_CPLX) + 1j * rng.normal(size=D_CPLX)
        vy = rng.normal(size=D_CPLX) + 1j * rng.normal(size=D_CPLX)
        lhs = np.vdot(G_mix @ vx, vy)
        rhs = np.vdot(vx, G_mix.conj().T @ vy)
        max_adj_err = max(max_adj_err, float(abs(lhs - rhs)))

    # Conjunctive asymmetric relation carrier R[3, 4, 4] (768 B complex128)
    # Roles:
    #   e0 = left_loop_role,   e1 = right_stagnation_role  -> R[1] binds (e0, e1) ONLY!
    #   e2 = left_domain_role, e3 = right_uncertain_role   -> R[2] binds (e2, e3) ONLY!
    #   (Asymmetric: e1^H R[1] e0 == 0, so role swap is strictly inactive!)
    R = np.zeros((N_CTRL, D_CPLX, D_CPLX), dtype=np.complex128)
    R[1] = imprint_operator([basis_e[1]], [basis_e[0]])  # e0 * e1^H => Re(e0^H R[1] e1) = 1.0, swapped = 0.0
    R[2] = imprint_operator([basis_e[3]], [basis_e[2]])  # e2 * e3^H => Re(e2^H R[2] e3) = 1.0, swapped = 0.0

    def eval_relation(R_mat: np.ndarray, u_L: np.ndarray, u_R: np.ndarray) -> float:
        return float(np.vdot(u_L, R_mat @ u_R).real)

    # 4 GFM-0.2 Causal Relation Ablations (verified for both R[1] and R[2])
    ablations = {
        "r1_compatible":   eval_relation(R[1], basis_e[0], basis_e[1]),
        "r1_null_mat":     eval_relation(np.zeros_like(R[1]), basis_e[0], basis_e[1]),
        "r1_incompatible": eval_relation(R[1], basis_e[0], basis_e[3]),
        "r1_role_swap":    eval_relation(R[1], basis_e[1], basis_e[0]),
        "r2_compatible":   eval_relation(R[2], basis_e[2], basis_e[3]),
        "r2_null_mat":     eval_relation(np.zeros_like(R[2]), basis_e[2], basis_e[3]),
        "r2_incompatible": eval_relation(R[2], basis_e[2], basis_e[1]),
        "r2_role_swap":    eval_relation(R[2], basis_e[3], basis_e[2]),
    }
    ablations_pass = (
        abs(ablations["r1_compatible"] - 1.0) < 1e-12
        and abs(ablations["r1_null_mat"]) < 1e-12
        and abs(ablations["r1_incompatible"]) < 1e-12
        and abs(ablations["r1_role_swap"]) < 1e-12
        and abs(ablations["r2_compatible"] - 1.0) < 1e-12
        and abs(ablations["r2_null_mat"]) < 1e-12
        and abs(ablations["r2_incompatible"]) < 1e-12
        and abs(ablations["r2_role_swap"]) < 1e-12
    )

    material_bytes = M.nbytes + R.nbytes
    assert material_bytes == 1536, f"Expected exact 1536 bytes, got {material_bytes}"

    audit = {
        "persistent_material_bytes": material_bytes,
        "M_bytes": M.nbytes,
        "R_bytes": R.nbytes,
        "M_sha256": hashlib.sha256(M.tobytes()).hexdigest(),
        "R_sha256": hashlib.sha256(R.tobytes()).hexdigest(),
        "superpositions_tested": 10000,
        "max_superposition_err": max_superpos_err,
        "commutator_M1_M2_fro": comm_12,
        "commutator_M0_M1_fro": comm_01,
        "mix_G_inv_minus_GH_fro": inv_vs_adj,
        "max_adjoint_identity_err": max_adj_err,
        "adjoint_gate_pass": max_adj_err < 1e-12 and inv_vs_adj > 0.1,
        "relation_ablations": ablations,
        "all_4_ablations_pass": ablations_pass,
    }
    return M, R, audit


def export_gfm1(path: Path, M: np.ndarray, R: np.ndarray, P_read: np.ndarray, W_steer: np.ndarray,
                read_layer: int = 20, write_layer: int = 28, write_scale: float = 0.0,
                thr_loop: float = 0.55, thr_pull: float = 0.55,
                decay: float = 0.90, self_feedback: float = 0.25, dejavu_thr: float = 0.92) -> None:
    assert M.shape == (N_CTRL, D_CPLX, D_CPLX) and M.dtype == np.complex128
    assert R.shape == (N_CTRL, D_CPLX, D_CPLX) and R.dtype == np.complex128
    assert P_read.shape == (24, N_EMBD) and W_steer.shape == (2, N_EMBD)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GFM1")
        f.write(struct.pack("<6I", 1, read_layer, write_layer, N_EMBD, N_CTRL, D_CPLX))
        f.write(struct.pack("<6f", write_scale, thr_loop, thr_pull, decay, self_feedback, dejavu_thr))
        f.write(np.ascontiguousarray(M, dtype=np.complex128).view(np.float64).tobytes())
        f.write(np.ascontiguousarray(R, dtype=np.complex128).view(np.float64).tobytes())
        f.write(np.ascontiguousarray(P_read, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(W_steer, dtype=np.float32).tobytes())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    M, R, audit = build_gfm02_material()
    (OUT_DIR / "gfm_n1_audit.json").write_text(json.dumps(audit, indent=2))
    print("=== GFM-0.2 MATHEMATICAL AUDIT ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    assert audit["adjoint_gate_pass"] and audit["all_4_ablations_pass"], "GFM audit failed!"

    # Seeded orthonormal read projection P_read [24, 2560] + zero steering for N1 parity check
    rng = np.random.default_rng(1729)
    raw = rng.normal(size=(24, N_EMBD)).astype(np.float32)
    Q, _ = np.linalg.qr(raw.T)  # [2560, 24]
    P_read = Q.T.astype(np.float32)  # [24, 2560] orthonormal rows
    W_steer = np.zeros((2, N_EMBD), dtype=np.float32)

    export_gfm1(GFM_FILE, M, R, P_read, W_steer, write_scale=0.0)
    print(f"[GFM1] exported {GFM_FILE} ({GFM_FILE.stat().st_size / 1024:.1f} KiB, 1536 B M+R)", flush=True)

    # Run native N1 parity & latency test on Qwen3.5-4B-MTP-Q8_0 (--spec-type draft-mtp)
    if TELEMETRY_LOG.exists():
        TELEMETRY_LOG.unlink()

    ds = json.loads(DATASET.read_text())
    tctrl = ds["control_test_tasks"]
    cached_by_id = json.loads(CTRL_CACHE.read_text())

    env_ex = {
        "MEMBRAN_GFM_FILE": str(GFM_FILE),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(TELEMETRY_LOG),
    }

    t0 = time.time()
    proc = start_server(env_ex, OUT_DIR / "server_n1_parity.log")
    rows = []
    try:
        for ck in tctrl:
            cid = ck["id"]
            res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
            ref = cached_by_id.get(cid, {})
            exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
            row = {
                "id": cid,
                "bit_identical": exact,
                "gen_tps": res["gen_tps"],
                "tokens": res["completion_tokens"],
                "sha_got": hashlib.sha256((res["reasoning"] + "|||" + res["content"]).encode()).hexdigest()[:16],
                "sha_ref": hashlib.sha256((ref.get("reasoning", "") + "|||" + ref.get("content", "")).encode()).hexdigest()[:16],
            }
            rows.append(row)
            print(f"[N1 PARITY] {cid}: bit_identical={exact} tps={res['gen_tps']} sha={row['sha_got']} vs {row['sha_ref']}", flush=True)
    finally:
        stop_server(proc)

    tele_lines = [json.loads(l) for l in TELEMETRY_LOG.read_text().splitlines() if l.strip()] if TELEMETRY_LOG.exists() else []
    mean_us = tele_lines[-1]["mean_us"] if tele_lines else -1.0
    total_toks_logged = sum(1 for _ in tele_lines)
    max_tok_seen = max((e["tok"] for e in tele_lines), default=0)

    report = {
        "gfm_file": str(GFM_FILE),
        "controls": rows,
        "all_bit_identical": all(r["bit_identical"] for r in rows) and len(rows) == 3,
        "telemetry_entries": total_toks_logged,
        "max_req_tokens_observed": max_tok_seen,
        "mean_step_us_per_token": mean_us,
        "sample_telemetry_tail": tele_lines[-5:],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "n1_parity_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== N1 PARITY & LATENCY REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
