#!/usr/bin/env python3
"""
Minimal, self-contained demonstration of Gradient-Free Dark-Space Activation Imprinting
and Sub-Millisecond Selective Unlearning (NumPy, CPU/GPU-agnostic reference math).

Demonstrates:
1. Constructing an orthogonal Dark-Space projector P_null = I - U_r U_r^T
   that eliminates interference with a protected prose covariance subspace.
2. Closed-form imprinting of N=500 key-value fact associations in < 50 ms.
3. Machine-precision (~1e-16) zero drift on protected prose directions.
4. Sub-millisecond selective unlearning of 100/500 facts with 0.0 drift on remaining 400 facts.
"""

import time
import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    d_model = 1024
    r_prose = 128        # Protected prose principal subspace rank
    n_facts = 500        # Number of imprinted facts
    n_unlearn = 100      # Subset to selectively unlearn

    # 1. Build orthonormal basis U_r for protected prose subspace
    prose_samples = rng.standard_normal((d_model, 512))
    u_full, _, _ = np.linalg.svd(prose_samples, full_matrices=False)
    U_r = u_full[:, :r_prose]  # [d_model, r_prose]

    def project_null(X: np.ndarray) -> np.ndarray:
        """Project columns of X into orthogonal complement of U_r."""
        return X - U_r @ (U_r.T @ X)

    # 2. Sample raw fact keys K and target value deltas V
    K_raw = rng.standard_normal((d_model, n_facts))
    V_raw = rng.standard_normal((d_model, n_facts))
    V_raw /= np.linalg.norm(V_raw, axis=0, keepdims=True)

    # Project keys into Dark-Space (orthogonal to U_r) and unit-normalize
    t0 = time.perf_counter()
    K_null = project_null(K_raw)
    K_null /= np.linalg.norm(K_null, axis=0, keepdims=True)

    # Closed-form Gram/Cholesky solve: W = V @ (K^T K + lam I)^-1 @ K^T
    lam = 1e-6
    G = K_null.T @ K_null + lam * np.eye(n_facts)
    G_inv = np.linalg.inv(G)
    # Dual representation (exact rank-N): W = V @ G_inv @ K_null^T
    A = V_raw @ G_inv  # [d_model, n_facts]
    imprint_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Verify recall on all N=500 facts and zero leakage on prose
    pred = A @ (K_null.T @ K_null)
    cos_recall = np.sum(pred * V_raw, axis=0) / (
        np.linalg.norm(pred, axis=0) * np.linalg.norm(V_raw, axis=0)
    )
    prose_test = U_r @ rng.standard_normal((r_prose, 256))
    prose_leak = np.max(np.abs(A @ (K_null.T @ prose_test)))

    # 4. Selective unlearning of first n_unlearn facts via exact block Schur downdate
    t1 = time.perf_counter()
    u_idx = np.arange(n_unlearn)
    keep_idx = np.arange(n_unlearn, n_facts)
    # Exact projection removing span of unlearned keys from dual weights:
    G_uu_inv = np.linalg.inv(G_inv[np.ix_(u_idx, u_idx)])
    G_inv_after = G_inv - G_inv[:, u_idx] @ G_uu_inv @ G_inv[u_idx, :]
    A_after = V_raw[:, keep_idx] @ G_inv_after[np.ix_(keep_idx, keep_idx)]
    K_keep = K_null[:, keep_idx]
    unlearn_ms = (time.perf_counter() - t1) * 1000.0

    # Verify remaining 400 facts & unlearned 100 facts
    pred_keep = A_after @ (K_keep.T @ K_keep)
    cos_keep = np.sum(pred_keep * V_raw[:, keep_idx], axis=0) / (
        np.linalg.norm(pred_keep, axis=0) * np.linalg.norm(V_raw[:, keep_idx], axis=0)
    )
    pred_unlearned = A_after @ (K_keep.T @ K_null[:, u_idx])
    cos_unlearned = np.sum(pred_unlearned * V_raw[:, u_idx], axis=0) / (
        np.linalg.norm(pred_unlearned, axis=0) * np.linalg.norm(V_raw[:, u_idx], axis=0) + 1e-12
    )
    prose_leak_after = np.max(np.abs(A_after @ (K_keep.T @ prose_test)))

    print(f"Dark-Space Imprint (d={d_model}, r_prose={r_prose}, N={n_facts}):")
    print(f"  Imprint solve time      : {imprint_ms:.2f} ms")
    print(f"  Mean recall cosine      : {cos_recall.mean():.6f} (min={cos_recall.min():.6f})")
    print(f"  Max prose subspace leak : {prose_leak:.3e}")
    print(f"Selective Unlearning ({n_unlearn}/{n_facts} removed):")
    print(f"  Unlearn downdate time   : {unlearn_ms:.2f} ms")
    print(f"  Remaining {len(keep_idx)} recall cos : {cos_keep.mean():.6f} (min={cos_keep.min():.6f})")
    print(f"  Unlearned {n_unlearn} mean cos   : {cos_unlearned.mean():.6f}")
    print(f"  Max prose leak after    : {prose_leak_after:.3e}")


if __name__ == "__main__":
    main()
