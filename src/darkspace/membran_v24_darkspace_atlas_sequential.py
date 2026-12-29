#!/usr/bin/env python3
"""
MEMBRAN V24 — Piecewise Mixture-of-Subspaces Dark-Space Atlas + Sequential Layer-by-Layer Coupling + <think> Trace Forensics.
Strict R1: Qwen/Qwen3.5-4B 100% FROZEN (0 Backprop, 0 AdamW, 0 LoRA, 0 weight blending,
0 hard-gates, 0 retry loops, 0% eval overlap, BANNED_LEAK=0).
"""
from __future__ import annotations

import argparse, json, math, os, re, sys, tempfile, time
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
from membran_v13_midlayer_residual_steering_g4 import apply_bridge_map, fit_procrustes_ridge_bridge
from membran_v15_2_n4_dual_donor_thinkcommit import ContrastiveThinkCommitOperator, extract_think_commit_operator_gpu
from membran_v15_unified_27b_ccore_midlayer_thinkfix import (
    V15_HOST_LAYERS, _get_decoder_layers, cleanup_cuda, collect_layer_and_norm_states,
    compute_nullspace_projectors, eval_py_and_nullmc_simple, load_frozen_bf16,
)
from membran_v16_qwen4_35b_donor_integration import (
    V16_DONOR_QWEN4, collect_states_qwen4_compat, compute_proportional_qwen4_layer_map, load_frozen_qwen4_bf16,
)
from membran_v17_4b_sota_multidomain import (
    BatchedThinkStateTrackerLogitsProcessor, _generate_batch_with_passive_tracker, load_v17_benchmark, strip_think_block,
)
from membran_v18_fundamental_27b_donor_4b import V18_DONOR27B_LAYERS, audit_calibration_overlap, build_fundamental_calibration_texts
from membran_v19_public_sota_benchmarks import (
    V19CommitOnlyHook, _atomic_write_json, compute_overall_delta_vs_base, gsm8k_exact_match, load_public_benchmarks, math500_match,
)

V24_BASE_MODEL, V24_DONOR_27B, V24_DONOR_QWEN4 = "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-27B", V16_DONOR_QWEN4
V24_HOST_LAYERS: tuple[int, ...] = tuple(V15_HOST_LAYERS)          # (13, 15, 17, 19)
V24_DONOR27B_LAYERS: tuple[int, ...] = tuple(V18_DONOR27B_LAYERS)  # (26, 30, 34, 38)
V24_COMMIT_LAYERS: tuple[int, ...] = (15, 19, 23, 27)
V24_ALL_ARMS: tuple[str, ...] = ("ARM_0_BASE_4B", "ARM_1_COMMIT_ONLY", "ARM_2_COMMIT_PLUS_DARKSPACE_ATLAS")
V24_TRACE_CATS: tuple[str, ...] = ("correct", "wrong_answer", "trunc_no_close", "format_parse_miss")
DEFAULT_BENCH_PATH = REPO_ROOT / "data" / "v17_multidomain_bench.json"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "v7_unified_corpus.json"


# --- 1. Closed-Form Spherical k-Means, Local Ridge+SVD & MixtureOfSubspacesDarkAtlas (0 Backprop) ---

def _spectral_effective_rank(mat: Any) -> float:
    import torch
    p = torch.linalg.svdvals(mat.float()).square()
    tot = float(p.sum().item())
    if tot <= 1e-12:
        return 0.0
    p = (p / tot).clamp_min(1e-12)
    return float(math.exp(-float((p * p.log()).sum().item())))

def _fit_ridge_svd_nullproj(H: Any, D: Any, P_null: Any, *, rank: int, ridge_alpha: float) -> tuple[Any, Any, Any, Any]:
    """Closed-form Tikhonov-Ridge + SVD(rank) + strict P_null projection (0 Backprop)."""
    import torch
    dim = int(H.shape[1])
    mu_h, mu_d = H.mean(dim=0, keepdim=True), D.mean(dim=0, keepdim=True)
    Hc, Dc = H - mu_h, D - mu_d
    gram, rhs = Hc.T @ Hc, Hc.T @ Dc
    lam = float(ridge_alpha) * float(torch.trace(gram).clamp_min(1e-8).item()) / float(dim)
    U, S, Vh = torch.linalg.svd(torch.linalg.solve(gram + lam * torch.eye(dim, device=H.device, dtype=torch.float32), rhs), full_matrices=False)
    r = max(1, min(int(rank), int(S.shape[0])))
    return U[:, :r].contiguous(), ((S[:r].unsqueeze(1) * Vh[:r, :]) @ P_null).contiguous(), mu_h.squeeze(0).contiguous(), (mu_d @ P_null).squeeze(0).contiguous()

def _spherical_kmeans(H_unit: Any, n_regions: int, n_iters: int = 25, seed: int = 24) -> Any:
    """Deterministic spherical k-Means on unit-normalized states (0 Backprop)."""
    import torch, torch.nn.functional as F
    N, K = int(H_unit.shape[0]), max(1, min(int(n_regions), int(H_unit.shape[0])))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    centers = [H_unit[int(torch.randint(0, N, (1,), generator=gen).item())]]
    max_sim = H_unit @ centers[0]
    for _ in range(1, K):
        centers.append(H_unit[int(torch.argmin(max_sim).item())])
        max_sim = torch.maximum(max_sim, H_unit @ centers[-1])
    C = F.normalize(torch.stack(centers, dim=0), dim=-1)
    for _ in range(n_iters):
        sims = H_unit @ C.T
        assign, new_C = torch.argmax(sims, dim=-1), C.clone()
        for k in range(K):
            sel = (assign == k)
            new_C[k] = F.normalize(H_unit[sel].mean(dim=0, keepdim=True), dim=-1).squeeze(0) if bool(sel.any()) else H_unit[int(torch.argmin(sims.max(dim=-1).values).item())]
        if float((new_C - C).norm().item()) < 1e-5:
            return new_C.contiguous()
        C = new_C
    return C.contiguous()

def _eval_delta_metrics(D_true_proj: Any, D_hat: Any) -> dict[str, float]:
    import torch.nn.functional as F
    ss_res = float(((D_true_proj - D_hat) ** 2).sum().item())
    ss_tot = float(((D_true_proj - D_true_proj.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-8).item())
    return {
        "test_r2": round(1.0 - (ss_res / ss_tot), 5),
        "test_cos": round(float(F.cosine_similarity(D_hat, D_true_proj, dim=-1).mean().item()), 5),
        "rel_l2": round(float((D_true_proj - D_hat).norm().item()) / float(D_true_proj.norm().clamp_min(1e-8).item()), 5),
        "pred_r_eff": round(_spectral_effective_rank(D_hat), 2),
    }

class MixtureOfSubspacesDarkAtlas:
    """Piecewise Dark-Space Atlas: K spherical regions x local rank-r P_null Ridge maps, soft Top-2 cosine routing."""

    def __init__(self, centroids: Any, U_all: Any, V_proj_all: Any, mu_all: Any, b_proj_all: Any, *, top_k: int = 2, route_temp: float = 0.10, device: str = "cpu") -> None:
        import torch, torch.nn.functional as F
        kw = {"device": device, "dtype": torch.float32}
        self.centroids = F.normalize(centroids.to(**kw), dim=-1).contiguous()
        self.U_all, self.V_proj_all = U_all.to(**kw).contiguous(), V_proj_all.to(**kw).contiguous()
        self.mu_all, self.b_proj_all = mu_all.to(**kw).contiguous(), b_proj_all.to(**kw).contiguous()
        self.n_regions, self.dim, self.local_rank = int(self.centroids.shape[0]), int(self.centroids.shape[1]), int(self.U_all.shape[2])
        self.top_k, self.route_temp = max(1, min(int(top_k), self.n_regions)), max(1e-4, float(route_temp))

    def predict_raw_delta(self, x: Any) -> Any:
        import torch, torch.nn.functional as F
        vals, idx = torch.topk(F.normalize(x, dim=-1) @ self.centroids.T, k=self.top_k, dim=-1)
        weights, delta = F.softmax(vals / self.route_temp, dim=-1), torch.zeros_like(x)
        for j in range(self.top_k):
            rk = idx[:, j]
            hc = (x - self.mu_all[rk]).unsqueeze(1)
            delta = delta + weights[:, j : j + 1] * (torch.bmm(torch.bmm(hc, self.U_all[rk]), self.V_proj_all[rk]).squeeze(1) + self.b_proj_all[rk])
        return delta

    def apply_delta(self, h: Any, scale: float, max_rel_norm: float, mask: Optional[Any] = None) -> Any:
        import torch
        if scale <= 0.0 or max_rel_norm <= 0.0:
            return h
        with torch.no_grad():
            orig_dtype, orig_shape = h.dtype, h.shape
            x = h.reshape(-1, orig_shape[-1]).float()
            scaled = self.predict_raw_delta(x) * float(scale)
            if mask is not None:
                scaled = scaled * mask
            cap = torch.clamp((float(max_rel_norm) * x.norm(dim=-1, keepdim=True).clamp_min(1e-6)) / scaled.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
            return (x + scaled * cap).to(orig_dtype).reshape(orig_shape)

    def to_state_dict(self) -> dict[str, Any]:
        import torch
        h16 = lambda t: t.detach().to("cpu", dtype=torch.float16).contiguous()
        return {"centroids": h16(self.centroids), "U_all": h16(self.U_all), "V_proj_all": h16(self.V_proj_all), "mu_all": h16(self.mu_all), "b_proj_all": h16(self.b_proj_all), "top_k": self.top_k, "route_temp": self.route_temp, "n_regions": self.n_regions, "local_rank": self.local_rank, "dim": self.dim}

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any], device: str = "cpu") -> "MixtureOfSubspacesDarkAtlas":
        return cls(sd["centroids"], sd["U_all"], sd["V_proj_all"], sd["mu_all"], sd["b_proj_all"], top_k=int(sd.get("top_k", 2)), route_temp=float(sd.get("route_temp", 0.10)), device=device)

def fit_darkspace_atlas_vs_global(
    H_4b: Any, D_target: Any, P_null: Any, *, n_regions: int = 16, local_rank: int = 32, top_m: int = 512,
    global_rank: int = 64, ridge_alpha: float = 0.25, route_temp: float = 0.10, train_frac: float = 0.85,
    device: str = "cpu", U_null: Optional[Any] = None,
) -> tuple[MixtureOfSubspacesDarkAtlas, dict[str, Any]]:
    """Fit MixtureOfSubspacesDarkAtlas AND Global Rank-64 baseline on identical split (0 Backprop)."""
    import torch, torch.nn.functional as F
    with torch.no_grad():
        H, D, P = H_4b.to(device=device, dtype=torch.float32), D_target.to(device=device, dtype=torch.float32), P_null.to(device=device, dtype=torch.float32)
        n_total, dim = int(H.shape[0]), int(H.shape[1])
        n_tr = max(4, min(n_total - 2, int(n_total * train_frac)))
        H_tr, D_tr, H_te, D_te_proj = H[:n_tr], D[:n_tr], H[n_tr:], D[n_tr:] @ P

        Ug, Vg, mug, bg = _fit_ridge_svd_nullproj(H_tr, D_tr, P, rank=global_rank, ridge_alpha=ridge_alpha)
        global_m = _eval_delta_metrics(D_te_proj, ((H_te - mug.unsqueeze(0)) @ Ug) @ Vg + bg.unsqueeze(0)) | {"operator_r_eff": round(_spectral_effective_rank(Vg), 2), "rank": int(Ug.shape[1])}

        H_tr_u = F.normalize(H_tr, dim=-1)
        K = max(1, min(int(n_regions), n_tr // 2))
        C = _spherical_kmeans(H_tr_u, K)
        M_eff = min(n_tr, max(int(top_m), min(n_tr, 2 * int(local_rank))))
        r_loc = min(int(local_rank), dim, M_eff)
        U_l, V_l, mu_l, b_l = [], [], [], []
        for k in range(K):
            _, top_idx = torch.topk(H_tr_u @ C[k], k=M_eff, largest=True)
            Uk, Vk, muk, bk = _fit_ridge_svd_nullproj(H_tr[top_idx], D_tr[top_idx], P, rank=r_loc, ridge_alpha=ridge_alpha)
            U_l.append(Uk); V_l.append(Vk); mu_l.append(muk); b_l.append(bk)

        atlas = MixtureOfSubspacesDarkAtlas(C, torch.stack(U_l), torch.stack(V_l), torch.stack(mu_l), torch.stack(b_l), top_k=min(2, K), route_temp=route_temp, device=device)
        atlas_m = _eval_delta_metrics(D_te_proj, atlas.predict_raw_delta(H_te)) | {"operator_r_eff": round(_spectral_effective_rank(atlas.V_proj_all.reshape(-1, dim)), 2), "total_nominal_rank": int(K * r_loc)}
        V_flat = atlas.V_proj_all.reshape(-1, dim)
        if U_null is not None:
            Un = U_null.to(device=device, dtype=torch.float32)
            null_leak = max(float((V_flat @ Un).norm(dim=-1).max().item()), float((atlas.b_proj_all @ Un).norm(dim=-1).max().item()))
        else:
            null_leak = max(float((V_flat - (V_flat @ P)).norm(dim=-1).max().item()), float((atlas.b_proj_all - (atlas.b_proj_all @ P)).norm(dim=-1).max().item()))

        return atlas, {
            "n_train": n_tr, "n_test": int(H_te.shape[0]), "n_regions": K, "local_rank": r_loc, "top_m": M_eff,
            "ridge_alpha": float(ridge_alpha), "route_temp": float(route_temp), "nullspace_leak_l2": round(null_leak, 9),
            "global_rank64": global_m, "darkspace_atlas": atlas_m,
            "atlas_minus_global": {"delta_test_r2": round(atlas_m["test_r2"] - global_m["test_r2"], 5), "delta_test_cos": round(atlas_m["test_cos"] - global_m["test_cos"], 5), "delta_rel_l2": round(atlas_m["rel_l2"] - global_m["rel_l2"], 5), "delta_operator_r_eff": round(atlas_m["operator_r_eff"] - global_m["operator_r_eff"], 2)},
        }


# --- 2. Unified Batched Controller (Dark-Space Atlas + V19 B_think_commit, inside <think> only) ---

class V24DarkSpaceAtlasController(V19CommitOnlyHook):
    """Applies MixtureOfSubspacesDarkAtlas (L13/15/17/19) + B_think_commit (L15/19/23/27) strictly inside <think>."""

    def __init__(self, atlas_layers: dict[int, MixtureOfSubspacesDarkAtlas], think_commit_op: ContrastiveThinkCommitOperator, *, atlas_scale: float = 0.08, atlas_max_rel_norm: float = 0.12) -> None:
        super().__init__(think_commit_op)
        self.atlas_layers = dict(atlas_layers)
        self.default_atlas_scale, self.default_atlas_max_rel_norm = float(atlas_scale), float(atlas_max_rel_norm)
        self.atlas_scale = self.atlas_max_rel_norm = 0.0

    def configure_arm(self, arm: str) -> None:
        if arm not in V24_ALL_ARMS:
            raise ValueError(f"Unsupported V24 arm '{arm}'. Valid: {V24_ALL_ARMS}")
        self.think_commit_op.active = (arm != "ARM_0_BASE_4B")
        self.atlas_scale, self.atlas_max_rel_norm = (self.default_atlas_scale, self.default_atlas_max_rel_norm) if arm == "ARM_2_COMMIT_PLUS_DARKSPACE_ATLAS" else (0.0, 0.0)

    def apply_atlas_batched(self, li: int, h: Any) -> Any:
        import torch
        if self._batch_in_think is None or self.atlas_scale <= 0.0 or self.atlas_max_rel_norm <= 0.0 or li not in self.atlas_layers or (h.ndim == 3 and h.shape[1] != 1):
            return h
        B = len(self._batch_in_think)
        if h.shape[0] != B or (not any(self._batch_in_think)):
            return h
        mask = torch.tensor([1.0 if it else 0.0 for it in self._batch_in_think], device=h.device, dtype=torch.float32).unsqueeze(-1)
        return self.atlas_layers[li].apply_delta(h, self.atlas_scale, self.atlas_max_rel_norm, mask=mask)

    def apply_layer_batched(self, li: int, h: Any) -> Any:
        return super().apply_layer_batched(li, self.apply_atlas_batched(li, h))

    def attach(self, model: Any) -> None:
        self.detach()
        layers_mod = _get_decoder_layers(model)
        for li in sorted(set(self.atlas_layers.keys()) | set(self.think_commit_op.layers)):
            def _mk(layer_i: int):
                def _hook(_m: Any, _i: Any, out: Any) -> Any:
                    h = self.apply_layer_batched(layer_i, out[0] if isinstance(out, tuple) else out)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _hook
            self._handles.append(layers_mod[li].register_forward_hook(_mk(li)))


# --- 3. Stage 1: Sequential Layer-by-Layer Coupling (build_sequential_atlas) ---

def compute_h3h4_propagation_metric(H_target_ref: Any, H_unsteered: Any, H_steered: Any) -> dict[str, float]:
    """H3'/H4 propagation: how much active predecessor layers reduce distance to H_donor at the next layer."""
    import torch.nn.functional as F
    u_err, s_err = float((H_target_ref - H_unsteered).norm(dim=-1).mean().item()), float((H_target_ref - H_steered).norm(dim=-1).mean().item())
    u_cos, s_cos = float(F.cosine_similarity(H_unsteered, H_target_ref, dim=-1).mean().item()), float(F.cosine_similarity(H_steered, H_target_ref, dim=-1).mean().item())
    return {"unsteered_l2_err": round(u_err, 5), "steered_l2_err": round(s_err, 5), "rel_err_reduction": round((u_err - s_err) / max(1e-8, u_err), 5), "unsteered_cos": round(u_cos, 5), "steered_cos": round(s_cos, 5), "cos_gain": round(s_cos - u_cos, 5)}

def _collect_steered_host_layer(host_model: Any, domain_seqs: list[list[int]], target_layer: int, prev_atlases: dict[int, MixtureOfSubspacesDarkAtlas], scale: float, max_rel_norm: float, stride: int, max_tokens_per_seq: int) -> Any:
    """Collect H_4b_steered(target_layer) with all already-fitted predecessor atlases (< target_layer) ACTIVE."""
    layers_mod, handles = _get_decoder_layers(host_model), []
    try:
        for li, atlas in sorted(prev_atlases.items()):
            if li >= target_layer:
                continue
            def _mk(op: MixtureOfSubspacesDarkAtlas):
                def _hook(_m: Any, _i: Any, out: Any) -> Any:
                    h = op.apply_delta(out[0] if isinstance(out, tuple) else out, scale, max_rel_norm)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _hook
            handles.append(layers_mod[li].register_forward_hook(_mk(atlas)))
        return collect_layer_and_norm_states(host_model, domain_seqs, [target_layer], capture_logits_top32=False, stride=stride, max_tokens_per_seq=max_tokens_per_seq)["layers"][target_layer]
    finally:
        for h in handles:
            h.remove()

def _load_or_collect_donor_cache(args: argparse.Namespace, domain_seqs: list[list[int]], cache_path: Path) -> tuple[str, list[int], dict[int, Any]]:
    import torch
    if args.reuse_donor_cache and cache_path.exists():
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        return str(d["donor_model"]), [int(x) for x in d["donor_layers"]], d["donor_layers_states"]
    if args.donor_mode == "qwen4":
        model_id = str(args.donor_qwen4)
        donor_model, _ = load_frozen_qwen4_bf16(model_id, trust_remote_code=True)
        lmap = compute_proportional_qwen4_layer_map(V24_HOST_LAYERS, n_donor_layers=len(_get_decoder_layers(donor_model)))
        d_layers = [int(lmap[lh]) for lh in V24_HOST_LAYERS]
        d_states = collect_states_qwen4_compat(donor_model, domain_seqs, d_layers, capture_logits_top32=False, stride=int(args.stride), max_tokens_per_seq=int(args.max_tokens_per_seq))["layers"]
    else:
        model_id = str(args.donor_27b)
        donor_model, _ = load_frozen_bf16(model_id, device="cuda:0", offload_auto=True)
        n_dl = len(_get_decoder_layers(donor_model))
        d_layers = [min(n_dl - 1, l) for l in V24_DONOR27B_LAYERS]
        d_states = collect_layer_and_norm_states(donor_model, domain_seqs, d_layers, capture_logits_top32=False, stride=int(args.stride), max_tokens_per_seq=int(args.max_tokens_per_seq))["layers"]
    del donor_model
    cleanup_cuda()
    torch.save({"donor_mode": args.donor_mode, "donor_model": model_id, "donor_layers": d_layers, "donor_layers_states": {int(k): v.detach().cpu() for k, v in d_states.items()}}, cache_path)
    return model_id, d_layers, d_states

def run_stage_build_sequential_atlas(args: argparse.Namespace) -> Path:
    import torch
    t0, out_dir, donor_mode = time.time(), Path(args.out_dir), str(args.donor_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"_v24_donor_{donor_mode}_cache.pt"
    bench, corpus_path = load_v17_benchmark(Path(args.bench_path)), Path(args.corpus_path)
    host_model, tok = load_frozen_bf16(args.base_model, device="cuda:0", offload_auto=False)
    cal_texts, null_texts, cal_meta, _ = build_fundamental_calibration_texts(bench, corpus_path, tokenizer=tok)
    cal_texts = cal_texts[: max(8, min(int(args.n_cal_seqs), len(cal_texts)))]
    overlap_audit = audit_calibration_overlap(cal_texts, bench)
    domain_seqs = [s for t in cal_texts if len(s := tok(t, add_special_tokens=False)["input_ids"][: int(args.max_cal_seq_tokens)]) >= 20]
    null_seqs = [s for t in null_texts if len(s := tok(t, add_special_tokens=False)["input_ids"][:512]) >= 16]
    p_null_by_layer = compute_nullspace_projectors(host_model, null_seqs, list(V24_HOST_LAYERS), rank=int(args.null_rank), device="cuda:0")
    unsteered_host = collect_layer_and_norm_states(host_model, domain_seqs, list(V24_HOST_LAYERS), capture_logits_top32=False, stride=int(args.stride), max_tokens_per_seq=int(args.max_tokens_per_seq))["layers"]
    del host_model; cleanup_cuda()
    donor_model_id, donor_layers, donor_states = _load_or_collect_donor_cache(args, domain_seqs, cache_path)
    host_model, _ = load_frozen_bf16(args.base_model, device="cuda:0", offload_auto=False)
    fitted_atlases: dict[int, MixtureOfSubspacesDarkAtlas] = {}
    atlas_sd, layer_metrics = {}, {}
    for l_host, l_donor in zip(V24_HOST_LAYERS, donor_layers):
        Hh_un = torch.nan_to_num(unsteered_host[l_host].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        Hh_st_raw = unsteered_host[l_host] if not fitted_atlases else _collect_steered_host_layer(host_model, domain_seqs, l_host, fitted_atlases, float(args.atlas_scale), float(args.atlas_max_rel_norm), int(args.stride), int(args.max_tokens_per_seq))
        Hh_st, Hd = torch.nan_to_num(Hh_st_raw.float(), nan=0.0, posinf=1e4, neginf=-1e4), torch.nan_to_num(donor_states[l_donor].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        fin = torch.isfinite(Hh_un).all(dim=-1) & torch.isfinite(Hh_st).all(dim=-1) & torch.isfinite(Hd).all(dim=-1)
        Hh_un, Hh_st, Hd = Hh_un[fin], Hh_st[fin], Hd[fin]
        n_tr = int(Hh_st.shape[0] * 0.85)
        b_un = fit_procrustes_ridge_bridge(Hd[:n_tr], Hh_un[:n_tr], Hd[n_tr:], Hh_un[n_tr:], ridge_rel=float(args.ridge_rel), device="cuda:0")
        h3h4_prop = compute_h3h4_propagation_metric(apply_bridge_map(Hd, b_un, device="cuda:0"), Hh_un.to("cuda:0"), Hh_st.to("cuda:0"))
        b_st = fit_procrustes_ridge_bridge(Hd[:n_tr], Hh_st[:n_tr], Hd[n_tr:], Hh_st[n_tr:], ridge_rel=float(args.ridge_rel), device="cuda:0")
        D_res = torch.nan_to_num(apply_bridge_map(Hd, b_st, device="cuda:0") - Hh_st.to("cuda:0"), nan=0.0, posinf=1e4, neginf=-1e4)
        atlas_op, stats = fit_darkspace_atlas_vs_global(Hh_st, D_res, p_null_by_layer[l_host], n_regions=int(args.n_regions), local_rank=int(args.local_rank), top_m=int(args.top_m), global_rank=64, ridge_alpha=float(args.ridge_atlas), route_temp=float(args.route_temp), device="cuda:0")
        fitted_atlases[l_host], atlas_sd[str(l_host)] = atlas_op, atlas_op.to_state_dict()
        key = f"L{l_host}<-L{l_donor}"
        layer_metrics[key] = {"n_tokens": int(Hh_st.shape[0]), "donor_dim": int(Hd.shape[1]), "host_dim": int(Hh_st.shape[1]), "bridge_cos": round(float(b_st["stats"]["test_procrustes_ridge"]["cos_full"]), 5), "active_predecessors": [l for l in sorted(fitted_atlases) if l < l_host], "h3h4_propagation": h3h4_prop, **stats}
        print(f"[V24 Build] {key} N={Hh_st.shape[0]}: Global64 r2={stats['global_rank64']['test_r2']} vs Atlas(K={stats['n_regions']}) r2={stats['darkspace_atlas']['test_r2']} | H3'/H4 err_red={h3h4_prop['rel_err_reduction']} | leak={stats['nullspace_leak_l2']}", flush=True)
        del D_res; cleanup_cuda()
    del host_model; cleanup_cuda()
    ckpt_path = out_dir / f"v24_darkspace_atlas_{donor_mode}.pt"
    ckpt = {"version": "v24_darkspace_atlas_sequential", "base_model": args.base_model, "donor_mode": donor_mode, "donor_model": donor_model_id, "host_layers": list(V24_HOST_LAYERS), "donor_layers": donor_layers, "n_regions": int(args.n_regions), "local_rank": int(args.local_rank), "top_m": int(args.top_m), "atlas_scale": float(args.atlas_scale), "atlas_max_rel_norm": float(args.atlas_max_rel_norm), "null_rank": int(args.null_rank), "atlases": atlas_sd, "layer_metrics": layer_metrics, "overlap_audit": overlap_audit, "cal_meta": cal_meta, "donor_cache_path": str(cache_path), "build_sec": round(time.time() - t0, 2)}
    torch.save(ckpt, ckpt_path)
    _atomic_write_json(out_dir / "v24_build_report.json", {k: v for k, v in ckpt.items() if k != "atlases"} | {"ckpt_path": str(ckpt_path), "ckpt_size_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3), "r1_ast": check_r1_ast_compliance(Path(__file__))})
    return ckpt_path


# --- 4. Stage 2: <think> Trace Forensics (eval_with_traces) ---

def classify_trace_outcome(raw_output: str, gold: str, natural_think_close: bool, detail_matcher: Callable[[str, str], tuple[bool, str, str]]) -> dict[str, Any]:
    """Classify generation into correct | trunc_no_close | format_parse_miss | wrong_answer."""
    is_ok, pred_ext, gold_ext = detail_matcher(raw_output, gold)
    final_body, p_str = strip_think_block(raw_output), str(pred_ext or "").strip()
    if is_ok:
        cat = "correct"
    elif not natural_think_close:
        cat = "trunc_no_close"
    elif (not p_str) or ("\\boxed{" not in final_body and not re.search(r"\d", p_str)):
        cat = "format_parse_miss"
    else:
        cat = "wrong_answer"
    think_trace = raw_output.split("</think>", 1)[0] if "</think>" in raw_output else raw_output
    return {"is_correct": bool(is_ok), "category": cat, "pred_extracted": p_str, "gold_extracted": str(gold_ext or ""), "think_trace": think_trace, "final_body": final_body}

def _eval_benchmark_with_traces(model: Any, tokenizer: Any, ctrl: V24DarkSpaceAtlasController, arm: str, bench_name: str, items: list[dict[str, Any]], sys_prompt: str, detail_matcher: Callable[[str, str], tuple[bool, str, str]], batch_size: int, max_new_tokens: int, trace_fh: Any) -> dict[str, Any]:
    t0, ok, nat, think_toks, cats = time.time(), 0, 0, [], {c: 0 for c in V24_TRACE_CATS}
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        outs = _generate_batch_with_passive_tracker(model, tokenizer, sys_prompt, [it["prompt"] for it in chunk], ctrl, max_new_tokens)
        for it, (txt, tel) in zip(chunk, outs):
            nat_close = bool(tel["natural_think_close"])
            cls = classify_trace_outcome(txt, it["gold"], nat_close, detail_matcher)
            ok += int(cls["is_correct"]); nat += int(nat_close); cats[cls["category"]] += 1
            think_toks.append(tel["think_tokens_used"] if tel["think_tokens_used"] is not None else tel["gen_tokens"])
            trace_fh.write(json.dumps({"arm": arm, "benchmark": bench_name, "id": it["id"], "prompt": it["prompt"], "gold": it["gold"], **cls, "natural_think_close": nat_close, "think_tokens_used": tel["think_tokens_used"], "gen_tokens": tel["gen_tokens"], "raw_output": txt}, ensure_ascii=False) + "\n")
        trace_fh.flush()
        done = start + len(chunk)
        print(f"[V24 Eval] {arm} {bench_name} {done}/{len(items)} acc={100.0 * ok / max(1, done):.1f}% cats={cats}", flush=True)
    total = len(items)
    return {"acc_pct": round(100.0 * ok / max(1, total), 2), "correct": ok, "total": total, "mean_think_tok": round(sum(think_toks) / max(1, len(think_toks)), 1), "nat_close_rate": round(nat / max(1, total), 4), "error_breakdown": cats, "elapsed_sec": round(time.time() - t0, 1)}

def run_stage_eval_with_traces(args: argparse.Namespace) -> Path:
    import torch
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path, traces_path = out_dir / "v24_eval_report.json", out_dir / "v24_traces.jsonl"
    ckpt_path = Path(args.atlas_ckpt) if args.atlas_ckpt else (out_dir / f"v24_darkspace_atlas_{args.donor_mode}.pt")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in V24_ALL_ARMS:
            raise ValueError(f"Unsupported V24 arm '{a}'. Valid: {V24_ALL_ARMS}")
    batch_size, corpus_path = max(1, int(args.batch_size)), Path(args.corpus_path)

    benches = load_public_benchmarks(int(args.n_gsm8k), int(args.n_math500), 0)
    model, tok = load_frozen_bf16(args.base_model, device="cuda:0", offload_auto=False)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    atlases = {int(k): MixtureOfSubspacesDarkAtlas.from_state_dict(v, device="cuda:0") for k, v in sd["atlases"].items()}
    commit_op = extract_think_commit_operator_gpu(model, tok, corpus_path, layers=V24_COMMIT_LAYERS, alpha=float(args.commit_alpha), onset_tokens=int(args.commit_onset), ramp_tokens=int(args.commit_ramp), device="cuda:0")
    ctrl = V24DarkSpaceAtlasController(atlases, commit_op, atlas_scale=float(args.atlas_scale), atlas_max_rel_norm=float(args.atlas_max_rel_norm))
    ctrl.attach(model)

    report: dict[str, Any] = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model, "donor_mode": sd.get("donor_mode", args.donor_mode),
        "atlas_ckpt": str(ckpt_path), "traces_jsonl": str(traces_path), "batch_size": batch_size, "max_new_tokens": int(args.max_new_tokens),
        "benchmark_counts": {"math500": len(benches["math500"]), "gsm8k": len(benches["gsm8k"])},
        "r1_ast": check_r1_ast_compliance(Path(__file__)), "layer_metrics": sd.get("layer_metrics", {}), "arms": {}, "overall_delta_vs_base": {},
    }
    bench_specs = (
        ("math500", "Solve the math problem step-by-step inside <think>...</think> and place your final answer inside \\boxed{answer}.", math500_match),
        ("gsm8k", "Solve the math word problem step-by-step inside <think>...</think> and give the final numerical answer in \\boxed{answer}.", gsm8k_exact_match),
    )
    try:
        with traces_path.open("w", encoding="utf-8") as tfh:
            for arm in arms:
                t_arm = time.time()
                ctrl.configure_arm(arm)
                report["arms"][arm] = {"harm_gate": eval_py_and_nullmc_simple(model, tok, corpus_path)}
                _atomic_write_json(rep_path, report)
                for bname, sys_p, matcher in bench_specs:
                    if benches[bname]:
                        report["arms"][arm][bname] = _eval_benchmark_with_traces(model, tok, ctrl, arm, bname, benches[bname], sys_p, matcher, batch_size, int(args.max_new_tokens), tfh)
                        report["arms"][arm]["elapsed_sec"] = round(time.time() - t_arm, 1)
                        report["overall_delta_vs_base"] = compute_overall_delta_vs_base(report["arms"])
                        _atomic_write_json(rep_path, report)
    finally:
        ctrl.detach()
        cleanup_cuda()
    _atomic_write_json(rep_path, report)
    return rep_path


# --- 5. Offline CPU Selftest (--selftest-cpu, Zero HF/Internet Dependency) ---

def run_cpu_selftest(bench_path: Path, corpus_path: Path) -> dict[str, Any]:
    import torch, torch.nn.functional as F
    t0 = time.time()
    torch.manual_seed(24)
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"

    bench = load_v17_benchmark(bench_path)
    _, _, cal_meta, overlap = build_fundamental_calibration_texts(bench, corpus_path, tokenizer=None)
    assert overlap["passed"] and overlap["exact_overlap"] == 0 and overlap["ngram6_overlap"] == 0 and overlap["banned_leak"] == 0

    # 1) Synthetic Nonlinear 4-Region Dark-Space Proof: Atlas >> Global Rank-64
    D, R_null, K_syn, N_per = 128, 16, 4, 160
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    U_null, P_null = Q[:, :R_null].contiguous(), (torch.eye(D) - Q[:, :R_null] @ Q[:, :R_null].T).contiguous()
    reg_centers = F.normalize(Q[:, R_null : R_null + K_syn].T, dim=-1)
    H_parts, D_parts = [], []
    for k in range(K_syn):
        hk = reg_centers[k : k + 1] * 3.0 + 0.35 * torch.randn(N_per, D)
        wk, bk = ((torch.randn(D, 24) @ torch.randn(24, D)) / 8.0) @ P_null, (torch.randn(1, D) * 0.4) @ P_null
        H_parts.append(hk); D_parts.append((hk @ wk + bk) + 0.01 * (torch.randn(N_per, D) @ P_null))
    perm = torch.randperm(K_syn * N_per)
    H_syn, D_syn = torch.cat(H_parts, dim=0)[perm], torch.cat(D_parts, dim=0)[perm]

    atlas_op, cmp = fit_darkspace_atlas_vs_global(H_syn, D_syn, P_null, n_regions=K_syn, local_rank=24, top_m=140, global_rank=64, ridge_alpha=0.05, route_temp=0.05, device="cpu", U_null=U_null)
    assert cmp["darkspace_atlas"]["test_r2"] > cmp["global_rank64"]["test_r2"] + 0.25 and cmp["darkspace_atlas"]["test_cos"] > cmp["global_rank64"]["test_cos"] + 0.10
    assert cmp["nullspace_leak_l2"] < 1e-5
    atlas_rt = MixtureOfSubspacesDarkAtlas.from_state_dict(atlas_op.to_state_dict(), device="cpu")
    assert atlas_rt.U_all.shape == (K_syn, D, 24) and bool(torch.isfinite(atlas_rt.V_proj_all).all())

    # 2) B=4 in_think mask (exact 0.0 outside <think>) + 0.0 Logit-Diff + norm cap
    sc = Q[:, R_null : R_null + 8]
    commit_op = ContrastiveThinkCommitOperator(layers=V24_COMMIT_LAYERS, alpha=0.20, onset_tokens=192, ramp_tokens=512, device="cpu")
    c_stats = commit_op.fit_from_paired_states({l: torch.randn(8, 8) @ sc.T + 2.0 * sc[:, 0] for l in V24_COMMIT_LAYERS}, {l: torch.randn(8, 8) @ sc.T - 2.0 * sc[:, 0] for l in V24_COMMIT_LAYERS}, {l: P_null for l in V24_COMMIT_LAYERS}, U_null_by_layer={l: U_null for l in V24_COMMIT_LAYERS})
    commit_leak = max(v["nullspace_leak_l2"] for v in c_stats.values())
    assert commit_leak < 1e-5

    ctrl = V24DarkSpaceAtlasController({l: atlas_op for l in V24_HOST_LAYERS}, commit_op, atlas_scale=0.10, atlas_max_rel_norm=0.15)
    mock_tok = type("_T", (), {"encode": lambda self, s, add_special_tokens=False: [999] if s == "</think>" else [10]})()
    tracker = BatchedThinkStateTrackerLogitsProcessor(tokenizer=mock_tok, padded_prompt_len=4, batch_size=4, controller=ctrl)
    scores, h_b4, h_pre = torch.randn(4, 256), torch.randn(4, 1, D), torch.randn(4, 6, D)
    ids_b4 = torch.tensor([[1, 2, 3, 4, 999], [1, 2, 3, 4, 10], [1, 2, 3, 4, 999], [1, 2, 3, 4, 12]])
    logit_diff_max = float((tracker(ids_b4, scores) - scores).abs().max().item())
    assert logit_diff_max == 0.0 and tracker.think_closed == [True, False, True, False]

    arm_l13_deltas: dict[str, list[float]] = {}
    for arm in V24_ALL_ARMS:
        ctrl.configure_arm(arm)
        assert torch.equal(ctrl.apply_layer_batched(13, h_pre), h_pre)
        out13, out15 = ctrl.apply_layer_batched(13, h_b4), ctrl.apply_layer_batched(15, h_b4)
        d13 = [round(float((out13[b] - h_b4[b]).norm().item()), 6) for b in range(4)]
        d15 = [round(float((out15[b] - h_b4[b]).norm().item()), 6) for b in range(4)]
        arm_l13_deltas[arm] = d13
        assert d13[0] == 0.0 and d13[2] == 0.0 and d15[0] == 0.0 and d15[2] == 0.0
        if arm == "ARM_0_BASE_4B":
            assert d13[1] == 0.0 and d13[3] == 0.0 and d15[1] == 0.0 and d15[3] == 0.0
        elif arm == "ARM_1_COMMIT_ONLY":
            assert d13[1] == 0.0 and d13[3] == 0.0 and d15[1] > 0.0 and d15[3] > 0.0
        else:
            assert d13[1] > 0.0 and d13[3] > 0.0 and d15[1] > 0.0 and d15[3] > 0.0
            for b in (1, 3):
                assert d13[b] <= 0.15 * float(h_b4[b].norm().item()) + 1e-5

    # 3) Sequential 2-Layer Residual-Error Reduction (H3'/H4 Propagation Proof)
    W_frozen, _ = torch.linalg.qr(torch.randn(D, D))
    H_d15 = (H_syn + D_syn) @ W_frozen + 0.15 * (torch.randn_like(H_syn) @ P_null)
    h3h4_seq = compute_h3h4_propagation_metric(H_d15, H_syn @ W_frozen, (H_syn + atlas_op.predict_raw_delta(H_syn)) @ W_frozen)
    assert h3h4_seq["rel_err_reduction"] > 0.30 and h3h4_seq["steered_l2_err"] < h3h4_seq["unsteered_l2_err"]

    # 4) v24_traces.jsonl Forensics Classification (all 4 categories)
    cases = [
        ("<think>2+2=4</think> Therefore \\boxed{4}.", "4", True, "correct"),
        ("<think>2+2=5</think> Therefore \\boxed{5}.", "4", True, "wrong_answer"),
        ("<think>working forever without closing", "4", False, "trunc_no_close"),
        ("<think>done</think> I cannot express a final answer.", "4", True, "format_parse_miss"),
    ]
    cat_counts = {c: 0 for c in V24_TRACE_CATS}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "v24_traces.jsonl"
        with tp.open("w", encoding="utf-8") as fh:
            for i, (txt, gold, nat_c, exp_cat) in enumerate(cases):
                res = classify_trace_outcome(txt, gold, nat_c, math500_match)
                assert res["category"] == exp_cat, f"Expected {exp_cat}, got {res}"
                cat_counts[res["category"]] += 1
                fh.write(json.dumps({"id": f"syn_{i}", **res}) + "\n")
        loaded = [json.loads(ln) for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(loaded) == 4 and {r["category"] for r in loaded} == set(V24_TRACE_CATS)

    return {
        "status": "CPU_SELFTEST_PASS", "r1_ast_violations": ast_res["violation_count"], "cal_meta": cal_meta,
        "overlap_audit": overlap, "nonlinear_4region_proof": cmp, "sequential_2layer_h3h4": h3h4_seq,
        "max_nullspace_leak_l2": round(max(cmp["nullspace_leak_l2"], commit_leak), 9), "logit_diff_max": logit_diff_max,
        "arm_l13_deltas_b4": arm_l13_deltas, "trace_forensics_categories": cat_counts, "arms_verified": list(V24_ALL_ARMS),
        "selftest_sec": round(time.time() - t0, 2),
    }

def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V24 Piecewise Dark-Space Atlas + Sequential Coupling + Trace Forensics")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--stage", {"choices": ["build_sequential_atlas", "eval_with_traces"], "default": "eval_with_traces"}),
        ("--donor-mode", {"choices": ["qwen4", "27b"], "default": "qwen4"}), ("--base-model", {"default": V24_BASE_MODEL}),
        ("--donor-qwen4", {"default": V24_DONOR_QWEN4}), ("--donor-27b", {"default": V24_DONOR_27B}),
        ("--bench-path", {"default": str(DEFAULT_BENCH_PATH)}), ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}),
        ("--out-dir", {"default": "/content/v24_out"}), ("--atlas-ckpt", {"default": ""}), ("--reuse-donor-cache", {"action": "store_true"}),
        ("--n-cal-seqs", {"type": int, "default": 48}), ("--max-cal-seq-tokens", {"type": int, "default": 1024}), ("--stride", {"type": int, "default": 2}),
        ("--max-tokens-per-seq", {"type": int, "default": 256}), ("--n-regions", {"type": int, "default": 16}), ("--local-rank", {"type": int, "default": 32}),
        ("--top-m", {"type": int, "default": 512}), ("--ridge-rel", {"type": float, "default": 0.05}), ("--ridge-atlas", {"type": float, "default": 0.25}),
        ("--route-temp", {"type": float, "default": 0.10}), ("--null-rank", {"type": int, "default": 128}), ("--atlas-scale", {"type": float, "default": 0.08}),
        ("--atlas-max-rel-norm", {"type": float, "default": 0.12}), ("--arms", {"default": ",".join(V24_ALL_ARMS)}), ("--commit-alpha", {"type": float, "default": 0.20}),
        ("--commit-onset", {"type": int, "default": 192}), ("--commit-ramp", {"type": int, "default": 512}), ("--n-math500", {"type": int, "default": 48}),
        ("--n-gsm8k", {"type": int, "default": 48}), ("--batch-size", {"type": int, "default": 16}), ("--max-new-tokens", {"type": int, "default": 2048}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(Path(args.bench_path), Path(args.corpus_path)), indent=2))
        print("OK run=v24_darkspace_atlas_cpu_selftest out=stdout")
    elif args.stage == "build_sequential_atlas":
        print(f"OK run=v24_build_sequential_atlas out={run_stage_build_sequential_atlas(args)}")
    else:
        print(f"OK run=v24_eval_with_traces out={run_stage_eval_with_traces(args)}")

if __name__ == "__main__":
    main()
