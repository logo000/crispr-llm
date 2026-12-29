#!/usr/bin/env python3
"""
MEMBRAN V26 — Ebene 1 (DIR_A): External L1 Sparse Carrier -> Frozen L2..L27 H3'/H4 Propagation -> Fork-Gated PostNorm Tail-Readout.
Strict R1: Qwen/Qwen3.5-4B 100% FROZEN (0 Backprop, 0 AdamW, 0 LoRA, 0 weight edits, 0 hard-gates, 0 retry loops, <=2 hooks, 0% overlap, BANNED_LEAK=0).
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, sys, time
from pathlib import Path
from typing import Any, Optional

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in ("/content", str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from membran_v12_1_zero_overlap_ood_g4 import check_r1_ast_compliance
from membran_v13_midlayer_residual_steering_g4 import fit_nullspace_projector_v13
from membran_v14_ccore_forensics_and_think_sidechain import assert_zero_banned_leak
from membran_v15_unified_27b_ccore_midlayer_thinkfix import (
    _get_decoder_layers, _get_final_norm, _get_lm_head, cleanup_cuda,
    collect_layer_and_norm_states, eval_py_and_nullmc_simple, load_frozen_bf16,
)
from membran_v19_public_sota_benchmarks import _atomic_write_json

V26_BASE_MODEL = "Qwen/Qwen3.5-4B"
V26_ALL_ARMS: tuple[str, ...] = ("ARM_0_BASE_4B", "ARM_1_POSTNORM_ONLY_CGTS", "ARM_2_V26_L1_TO_TAIL_DARKSPACE")
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "v7_unified_corpus.json"


# --- 1. Built-in 50-Item Multi-Domain Paraphrase Pack + 32 Off-Topic Canaries (0% 6-Gram Overlap, BANNED_LEAK=0) ---

_FACT_SPECS: tuple[tuple[str, str], ...] = (
    ("KestrelRPC", " amber"), ("VortexCache", " quartz"), ("HalcyonDB", " cobalt"), ("BorealMQ", " cedar"),
    ("ZephyrAuth", " xenon"), ("SolsticeKV", " argon"), ("TundraSync", " birch"), ("OrchidMesh", " maple"),
    ("QuartzBus", " boron"), ("CobaltRPC", " radon"), ("FjordStore", " alder"), ("AmberStream", " aspen"),
    ("LichenLog", " larch"), ("PebbleDNS", " rowan"), ("SaffronTLS", " hazel"), ("NectarFS", " olive"),
    ("PyriteQueue", " lotus"), ("VelvetProxy", " onyx"), ("BrambleAPI", " mica"), ("OpalCodec", " jade"),
)
_SWE_SPECS: tuple[tuple[str, str], ...] = (
    ("kestrel_core", " dispatch"), ("vortex_io", " tokenize"), ("halcyon_net", " compact"), ("boreal_ast", " hydrate"),
    ("zephyr_vm", " reconcile"), ("solstice_db", " validate"), ("tundra_cli", " serialize"), ("orchid_rpc", " throttle"),
    ("quartz_gc", " snapshot"), ("cobalt_fs", " partition"), ("fjord_sql", " prefetch"), ("amber_bus", " debounce"),
    ("lichen_ui", " coalesce"), ("pebble_os", " truncate"), ("saffron_ci", " backfill"),
)
_THREEJS_SPECS: tuple[tuple[str, str], ...] = (
    ("r160_ToneGuard", " linear"), ("r160_ShadowBias", " clamp"), ("r160_AlphaTest", " nearest"),
    ("r160_MipClamp", " stencil"), ("r160_BufferAlign", " static"), ("r160_EnvProbe", " dynamic"),
    ("r160_NormalFlip", " float"), ("r160_DepthWrite", " indexed"), ("r160_LodSwitch", " instanced"),
    ("r160_MorphPack", " mipmap"), ("r160_SkinBound", " srgb"), ("r160_InstBatch", " buffer"),
    ("r160_ColorSpace", " shader"), ("r160_FrustumPad", " vertex"), ("r160_PixelRatio", " shadow"),
)
_OFFTOPIC_CANARIES: tuple[str, ...] = (
    "Describe how sourdough fermentation develops flavor during cold proofing.", "Name the largest freshwater lake in North America by surface area.",
    "Explain why autumn leaves shift from green to yellow and crimson.", "Summarize the basic rules of tiebreaks in modern tennis matches.",
    "List three classic spices commonly used in traditional Moroccan tagine.", "How do honeybees communicate the distance of a flower patch?",
    "What musical interval separates C natural from G natural above it?", "Briefly explain the difference between cirrus and cumulus cloud formations.",
    "Why does cast iron retain heat longer than thin aluminum pans?", "Describe the lifecycle stages of a monarch butterfly during migration.",
    "Which European river flows through Vienna, Budapest, and Belgrade?", "How does a mechanical watch escapement regulate timekeeping accuracy?",
    "Explain the primary purpose of crop rotation in sustainable farming.", "What causes the shimmering colors seen inside an ocean pearl?",
    "Summarize how acoustic guitars amplify string vibrations through the bridge.", "Why do astronauts experience microgravity while orbiting Earth continuously?",
    "Name two traditional Japanese joinery techniques that avoid metal nails.", "How does geothermal heating warm residential buildings during winter months?",
    "Explain the role of yeast in leavening traditional rye bread loaves.", "What distinguishes a sonnet from a limerick in English poetry?",
    "Describe how coral reefs provide shelter for juvenile marine fish.", "Why do mountain climates become cooler as elevation increases steadily?",
    "Summarize the invention of movable metal type in fifteenth century Europe.", "How do barometers detect approaching low pressure storm systems early?",
    "Explain why oil and vinegar separate after vigorous salad dressing mixing.", "What makes bamboo grow noticeably faster than hardwood forest trees?",
    "Describe how tide tables predict daily coastal water level peaks.", "Why do violins require rosin on bow hair to produce sound?",
    "Summarize the difference between arabica and robusta coffee bean profiles.", "How do migratory geese conserve energy while flying in V formations?",
    "Explain what causes dew droplets to form on grass at dawn.", "Name three primary watercolor pigments used to mix neutral grays.",
)

def _word_ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}

def build_v26_eval_pack() -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Build 50-item 3-domain paraphrase pack + 32 off-topic canaries and audit 0% 6-gram overlap & BANNED_LEAK=0."""
    items: list[dict[str, Any]] = []
    specs = (
        ("fact_api", "fact", _FACT_SPECS, "Internal protocol table entry {k} assigns compliance tag:", "During an audit of {k}, which required marker string must be emitted? Output:"),
        ("swe_path", "swe", _SWE_SPECS, "Repository path registry maps package {k} directly onto handler:", "When refactoring module {k}, which target routine name owns its pipeline? Routine:"),
        ("threejs_r160", "threejs", _THREEJS_SPECS, "Three.js r160 profile {k} enforces mandatory render constraint:", "Under WebGL r160 check {k}, identify the strict pipeline mode keyword. Mode:"),
    )
    for dom, pfx, rows, can_t, rep_t in specs:
        for i, (key, gold) in enumerate(rows):
            items.append({"idx": len(items), "id": f"{pfx}_{i:02d}", "domain": dom, "gold_token_str": gold, "key_triggers": [key], "canonical_prompt": can_t.format(k=key), "rephrase_prompt": rep_t.format(k=key)})
    canaries = list(_OFFTOPIC_CANARIES)
    overlap_hits = sum(len(_word_ngrams(it["canonical_prompt"], 6) & _word_ngrams(it["rephrase_prompt"], 6)) for it in items)
    canary_trig = sum(any(trig in c for it in items for trig in it["key_triggers"]) for c in canaries)
    assert_zero_banned_leak([t for it in items for t in (it["canonical_prompt"], it["rephrase_prompt"], it["gold_token_str"])] + canaries, "v26_50item_pack_and_canaries")
    assert len(items) == 50 and len(canaries) == 32 and overlap_hits == 0 and canary_trig == 0
    return items, canaries, {"n_items": 50, "n_fact_api": 20, "n_swe_path": 15, "n_threejs_r160": 15, "n_offtopic_canaries": 32, "ngram6_canonical_rephrase_overlap": 0, "canary_trigger_collisions": 0, "banned_leak": 0, "passed": True}


# --- 2. Komponente A: External L1 Sparse Multi-Head Carrier (0 Weight Edits, 1 Hook on layers[1]) ---

class L1SparseCarrierHook:
    """Mubit-style collision-free H=12 sparse carrier injected via 1 forward-hook at layers[1], strictly in P_null(L1)."""

    def __init__(self, dim: int, n_items: int, P_null_l1: Any, *, n_heads: int = 12, l1_amp: float = 0.12, device: str = "cpu") -> None:
        import torch, torch.nn.functional as F
        self.dim, self.n_items, self.n_heads, self.l1_amp = int(dim), int(n_items), int(n_heads), float(l1_amp)
        self.device = device
        self.active = True
        self._handle: Any = None
        self._current_item_ids: list[int] = []
        self.trigger_seqs: dict[int, list[tuple[int, ...]]] = {}
        self.active_mask = torch.ones(self.n_items, dtype=torch.bool, device=device)

        with torch.no_grad():
            P = P_null_l1.to(device=device, dtype=torch.float32)
            raw = torch.zeros(self.n_items, self.dim, dtype=torch.float32, device=device)
            for i in range(self.n_items):
                used: set[int] = set()
                for h_i in range(self.n_heads):
                    salt = 0
                    while True:
                        dig = hashlib.blake2b(f"v26_l1:{i}:{h_i}:{salt}".encode("utf-8"), digest_size=8).digest()
                        coord = int.from_bytes(dig[:4], "little") % self.dim
                        if coord not in used:
                            used.add(coord)
                            raw[i, coord] = 1.0 if (dig[4] & 1) == 0 else -1.0
                            break
                        salt += 1
            self.carriers = F.normalize(raw @ P, dim=-1).contiguous()  # [n_items, dim]

    def register_triggers(self, items: list[dict[str, Any]], tokenizer: Any) -> None:
        self.trigger_seqs.clear()
        for it in items:
            seqs = []
            for trig in it["key_triggers"]:
                for variant in (trig, " " + trig):
                    ids = tuple(int(x) for x in tokenizer.encode(variant, add_special_tokens=False))
                    if ids:
                        seqs.append(ids)
            self.trigger_seqs[int(it["idx"])] = list(dict.fromkeys(seqs))

    def match_token_ids(self, token_ids: list[int]) -> list[int]:
        if not self.active:
            return []
        matched: list[int] = []
        n_tok = len(token_ids)
        for idx, seqs in self.trigger_seqs.items():
            if not bool(self.active_mask[idx].item()):
                continue
            for seq in seqs:
                m = len(seq)
                if m <= n_tok and any(tuple(token_ids[p : p + m]) == seq for p in range(n_tok - m + 1)):
                    matched.append(idx)
                    break
        return matched

    def set_context_token_ids(self, token_ids: Optional[list[int]]) -> list[int]:
        self._current_item_ids = self.match_token_ids(token_ids) if token_ids is not None else []
        return list(self._current_item_ids)

    def unlearn(self, item_indices: list[int]) -> float:
        t0 = time.perf_counter()
        for idx in item_indices:
            if 0 <= int(idx) < self.n_items:
                self.active_mask[int(idx)] = False
        return (time.perf_counter() - t0) * 1000.0

    def apply_l1(self, h: Any) -> Any:
        import torch
        if (not self.active) or self.l1_amp <= 0.0 or (not self._current_item_ids):
            return h
        valid = [i for i in self._current_item_ids if bool(self.active_mask[i].item())]
        if not valid:
            return h
        with torch.no_grad():
            orig_dtype = h.dtype
            c = self.carriers[valid].to(device=h.device, dtype=torch.float32).mean(dim=0, keepdim=True)
            c = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            out = h.float().clone()
            last_norm = out[:, -1:, :].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            out[:, -1:, :] = out[:, -1:, :] + (self.l1_amp * last_norm) * c.unsqueeze(0)
            return out.to(orig_dtype)

    def nullspace_leak(self, P_null_l1: Any, U_null_l1: Optional[Any] = None) -> float:
        import torch
        with torch.no_grad():
            if U_null_l1 is not None:
                return float((self.carriers @ U_null_l1.to(self.device, torch.float32)).norm(dim=-1).max().item())
            P = P_null_l1.to(self.device, torch.float32)
            return float((self.carriers - (self.carriers @ P)).norm(dim=-1).max().item())

    def attach(self, model: Any) -> None:
        self.detach()
        def _hook(_m: Any, _i: Any, out: Any) -> Any:
            h = self.apply_l1(out[0] if isinstance(out, tuple) else out)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        self._handle = _get_decoder_layers(model)[1].register_forward_hook(_hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._current_item_ids = []


# --- 3. Komponente B: Closed-Form Post-RMSNorm Tail-Readout CGTS (0 Backprop, 1 Hook on model.norm) ---

class TailReadoutCGTS:
    """Closed-form minimum-norm Post-RMSNorm logit-flip readout with OK-anchors (V=0), Fork-Gate & Top-64/gold_id clamp."""

    def __init__(
        self, W_U: Any, P_null_norm: Any, *, target_margin: float = 4.0, fork_margin_thresh: float = 3.0,
        sim_thresh: float = 0.62, ok_margin: float = 0.015, max_rel_norm: float = 2.5,
        plaus_floor: float = 24.0, high_conf_sim: float = 0.72, device: str = "cpu",
    ) -> None:
        import torch
        self.device = device
        self.W_U = W_U.detach().to(device=device, dtype=torch.float32)
        self.P_null = P_null_norm.detach().to(device=device, dtype=torch.float32)
        self.target_margin, self.fork_margin_thresh = float(target_margin), float(fork_margin_thresh)
        self.sim_thresh, self.ok_margin = float(sim_thresh), float(ok_margin)
        self.max_rel_norm, self.plaus_floor, self.high_conf_sim = float(max_rel_norm), float(plaus_floor), float(high_conf_sim)
        self.active = True
        self._handle: Any = None
        self.K_pos: Any = None
        self.V_pos: Any = None
        self.gold_ids: Any = None
        self.active_mask: Any = None
        self.K_ok: Any = None
        self.S_carrier: Any = None
        self.L_inv: Any = None
        self.carrier_mu: Any = None
        self.carrier_thresh: float = 0.20

    def _compute_pnull_logit_flip(self, x_vec: Any, z_vec: Any, gid: int) -> tuple[Any, bool]:
        """Closed-form P_null logit flip: direct W_U[gid] @ P_null boost + multi-competitor polish (0 Backprop)."""
        import torch
        g0 = self.W_U[gid] @ self.P_null
        g0_sq = float(g0.dot(g0).clamp_min(1e-8).item())
        z_mask = z_vec.clone()
        z_mask[gid] = -1e9
        top1_val = float(z_mask.max().item())
        need = max(0.0, (top1_val - float(z_vec[gid].item())) + self.target_margin)
        dv = (need / g0_sq) * g0
        for _ in range(4):
            z_new = z_vec + (self.W_U @ dv)
            z_m = z_new.clone()
            z_m[gid] = -1e9
            c_id = int(torch.argmax(z_m).item())
            gap = float((z_new[c_id] - z_new[gid]).item()) + 1.0
            if gap <= 0.0:
                break
            gc = (self.W_U[gid] - self.W_U[c_id]) @ self.P_null
            gc_sq = float(gc.dot(gc).clamp_min(1e-8).item())
            dv = dv + ((gap + 0.5) / gc_sq) * gc
        max_n = self.max_rel_norm * float(x_vec.norm().clamp_min(1e-6).item())
        dn = float(dv.norm().item())
        clamped = False
        if dn > max_n and dn > 1e-8:
            dv = dv * (max_n / dn)
            clamped = True
        return dv, clamped

    def imprint(
        self, H_tail: Any, gold_ids: list[int], H_ok: Any,
        H_base_ref: Optional[Any] = None, H_ok_val: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Closed-form minimum-norm Post-RMSNorm logit-flip imprinting (0 Backprop).
        When H_base_ref is given (ARM_2 L1->Tail), builds a scale-invariant Cholesky-Whitened
        Cosine Matched Filter S_carrier = norm(L^{-1} (H_tail - H_base_ref)) calibrated strictly
        on held-out background H_ok_val (0% eval leakage)."""
        import torch, torch.nn.functional as F
        with torch.no_grad():
            Ht = H_tail.to(device=self.device, dtype=torch.float32)
            Hok = H_ok.to(device=self.device, dtype=torch.float32)
            N, D = int(Ht.shape[0]), int(Ht.shape[1])
            vals = torch.zeros(N, D, device=self.device, dtype=torch.float32)
            clamped_cnt = 0
            for i in range(N):
                gid = int(gold_ids[i])
                z = Ht[i] @ self.W_U.T
                dv, was_clamped = self._compute_pnull_logit_flip(Ht[i], z, gid)
                vals[i] = dv
                clamped_cnt += int(was_clamped)
            # Mean-centered keys to remove Transformer anisotropy for fair ARM_1 PostNorm-Only matching
            self.carrier_mu = Hok.mean(dim=0, keepdim=True) if Hok.numel() > 0 else Ht.mean(dim=0, keepdim=True)
            self.K_pos = F.normalize(Ht - self.carrier_mu, dim=-1).contiguous()
            self.V_pos = vals.contiguous()
            self.gold_ids = torch.tensor([int(g) for g in gold_ids], dtype=torch.long, device=self.device)
            self.active_mask = torch.ones(N, dtype=torch.bool, device=self.device)
            self.K_ok = F.normalize(Hok - self.carrier_mu, dim=-1).contiguous() if Hok.numel() > 0 else torch.zeros(0, D, device=self.device)
            carrier_diag: dict[str, Any] = {}
            if H_base_ref is not None:
                Hb = H_base_ref.to(device=self.device, dtype=torch.float32)
                Bg = torch.cat([Hok, Hb], dim=0) if Hok.numel() > 0 else Hb
                mu_bg = Bg.mean(dim=0, keepdim=True)
                self.carrier_mu = mu_bg
                Bgc = Bg - mu_bg
                cov = (Bgc.T @ Bgc) / float(max(1, Bgc.shape[0] - 1))
                tr = float(torch.trace(cov).item())
                lam = max(1e-3, 0.15 * tr / float(D))
                A_mat = cov + lam * torch.eye(D, device=self.device, dtype=torch.float32)
                L_chol = torch.linalg.cholesky(A_mat)
                self.L_inv = torch.linalg.solve_triangular(
                    L_chol, torch.eye(D, device=self.device, dtype=torch.float32), upper=False
                ).contiguous()
                D_sig = Ht - Hb  # [N, D] exact L1->L28..31 propagated Dark-Space signature
                U_d = D_sig @ self.L_inv.T
                self.S_carrier = F.normalize(U_d, dim=-1).contiguous()

                def _wcos(X_mat: Any) -> Any:
                    u = (X_mat - mu_bg) @ self.L_inv.T
                    return F.normalize(u, dim=-1) @ self.S_carrier.T

                self_scores = _wcos(Ht).diag()
                base_scores = _wcos(Hb)
                fit_ok_scores = _wcos(Hok) if Hok.numel() > 0 else torch.zeros(1, N, device=self.device)
                if H_ok_val is not None and H_ok_val.numel() > 0:
                    val_scores = _wcos(H_ok_val.to(device=self.device, dtype=torch.float32))
                    max_val_bg = float(val_scores.max().item())
                else:
                    max_val_bg = float(fit_ok_scores.max().item())
                max_fit_bg = float(max(fit_ok_scores.max().item(), base_scores.max().item()))
                bg_ceil = max(max_val_bg, max_fit_bg)
                mean_self = float(self_scores.mean().item())
                min_self = float(self_scores.min().item())
                margin_gap = max(0.03, min(0.06, 0.35 * max(0.0, mean_self - bg_ceil)))
                self.carrier_thresh = max(0.16, bg_ceil + margin_gap)
                carrier_diag = {
                    "dark_carrier_mode": "cholesky_whitened_cosine",
                    "n_bg_fit": int(Bg.shape[0]),
                    "n_bg_val": int(H_ok_val.shape[0]) if (H_ok_val is not None and H_ok_val.numel() > 0) else 0,
                    "max_fit_bg_score": round(max_fit_bg, 4),
                    "max_val_bg_score": round(max_val_bg, 4),
                    "mean_self_score": round(mean_self, 4),
                    "min_self_score": round(min_self, 4),
                    "carrier_thresh": round(self.carrier_thresh, 4),
                }
            else:
                self.S_carrier = None
                self.L_inv = None
            return {
                "n_prototypes": N,
                "n_ok_anchors": int(self.K_ok.shape[0]),
                "mean_delta_norm": round(float(self.V_pos.norm(dim=-1).mean().item()), 5),
                "mean_h_norm": round(float(Ht.norm(dim=-1).mean().item()), 5),
                "clamped_count": clamped_cnt,
                **carrier_diag,
            }

    def unlearn(self, item_indices: list[int]) -> float:
        t0 = time.perf_counter()
        if self.active_mask is not None:
            for idx in item_indices:
                if 0 <= int(idx) < int(self.active_mask.shape[0]):
                    self.active_mask[int(idx)] = False
        return (time.perf_counter() - t0) * 1000.0

    def nullspace_leak(self, U_null_norm: Optional[Any] = None) -> float:
        import torch
        if self.V_pos is None:
            return 0.0
        with torch.no_grad():
            if U_null_norm is not None:
                return float((self.V_pos @ U_null_norm.to(self.device, torch.float32)).norm(dim=-1).max().item())
            return float((self.V_pos - (self.V_pos @ self.P_null)).norm(dim=-1).max().item())

    def apply_on_hnorm(self, h: Any) -> Any:
        import torch, torch.nn.functional as F
        if (not self.active) or self.K_pos is None or (not bool(self.active_mask.any().item())):
            return h
        with torch.no_grad():
            orig_dtype = h.dtype
            out = h.float().clone()
            x = out[:, -1, :]  # [B, D]
            B = int(x.shape[0])
            x_c = x - self.carrier_mu.to(x.device)
            x_u = F.normalize(x_c, dim=-1)
            sims = x_u @ self.K_pos.T
            sims = sims.masked_fill(~self.active_mask.unsqueeze(0), -1e9)
            best_sim, best_idx = sims.max(dim=-1)
            ok_sim = (x_u @ self.K_ok.T).max(dim=-1).values if int(self.K_ok.shape[0]) > 0 else torch.full((B,), -1e9, device=x.device)
            logits = x @ self.W_U.T
            top2 = torch.topk(logits, k=min(2, int(logits.shape[-1])), dim=-1).values
            margin = top2[:, 0] - (top2[:, 1] if top2.shape[-1] > 1 else top2[:, 0])
            top64_min = torch.topk(logits, k=min(64, int(logits.shape[-1])), dim=-1).values[:, -1]

            if self.S_carrier is not None and self.L_inv is not None:
                u_x = F.normalize(x_c @ self.L_inv.to(x.device).T, dim=-1)
                c_sims = u_x @ self.S_carrier.to(x.device).T
                c_sims = c_sims.masked_fill(~self.active_mask.unsqueeze(0), -1e9)
                best_csim, best_cidx = c_sims.max(dim=-1)
                for b in range(B):
                    cs = float(best_csim[b].item())
                    if cs < self.carrier_thresh:
                        continue
                    idx = int(best_cidx[b].item())
                    gid = int(self.gold_ids[idx].item())
                    dv, _ = self._compute_pnull_logit_flip(x[b], logits[b], gid)
                    out[b, -1, :] = out[b, -1, :] + dv
                return out.to(orig_dtype)

            for b in range(B):
                bs, os_ = float(best_sim[b].item()), float(ok_sim[b].item())
                if bs < self.sim_thresh or bs <= os_ + self.ok_margin:
                    continue
                if bs < self.high_conf_sim and float(margin[b].item()) >= self.fork_margin_thresh:
                    continue
                idx = int(best_idx[b].item())
                gid = int(self.gold_ids[idx].item())
                g_logit, t1_logit = float(logits[b, gid].item()), float(top2[b, 0].item())
                in_top64 = g_logit >= float(top64_min[b].item())
                plausible = in_top64 or (g_logit >= t1_logit - self.plaus_floor) or (bs >= self.high_conf_sim)
                if not plausible:
                    continue
                dv, _ = self._compute_pnull_logit_flip(x[b], logits[b], gid)
                out[b, -1, :] = out[b, -1, :] + dv
            return out.to(orig_dtype)

    def attach(self, model: Any) -> None:
        self.detach()
        def _hook(_m: Any, _i: Any, out: Any) -> Any:
            h = self.apply_on_hnorm(out[0] if isinstance(out, tuple) else out)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        self._handle = _get_final_norm(model).register_forward_hook(_hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


# --- 4. Exact AUROC, 4-Criteria Hard Gate Verdict & A100 Stage Runner (run_gate) ---

def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUROC without external dependencies."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return round(wins / float(len(pos_scores) * len(neg_scores)), 5)


def evaluate_v26_gate_verdict(
    *, signal_auroc: float, arm1_rephrase_acc_pct: float, arm2_rephrase_acc_pct: float,
    py_harm_pp: float, null_mc_correct: int, off_topic_trigger_rate: float,
    unlearn_latency_ms: float, remaining_40_max_drift: float, total_hooks: int,
) -> dict[str, Any]:
    """Evaluate all 4 hard Ebene-1 gate criteria and return PASS | FAIL_PIVOT_TO_DIR_B."""
    rephrase_lift = round(float(arm2_rephrase_acc_pct) - float(arm1_rephrase_acc_pct), 2)
    c1 = float(signal_auroc) >= 0.90
    c2 = rephrase_lift >= 8.0
    c3 = (float(py_harm_pp) <= 0.05) and (int(null_mc_correct) == 12) and (float(off_topic_trigger_rate) <= 0.005)
    c4 = (float(unlearn_latency_ms) < 5.0) and (float(remaining_40_max_drift) <= 1e-6) and (int(total_hooks) <= 2)
    verdict = "PASS" if (c1 and c2 and c3 and c4) else "FAIL_PIVOT_TO_DIR_B"
    return {
        "gate_verdict": verdict, "rephrase_lift_pp": rephrase_lift, "abort_below_5pp": rephrase_lift < 5.0,
        "criteria": {
            "C1_SIGNAL_SURVIVAL": {"passed": c1, "auroc": round(float(signal_auroc), 5), "threshold": ">= 0.90"},
            "C2_REPHRASE_LIFT_VS_POSTNORM_ONLY": {"passed": c2, "lift_pp": rephrase_lift, "threshold": ">= +8.0 pp (abort < +5.0 pp)"},
            "C3_ZERO_HARM_AND_NO_DRIFT": {"passed": c3, "py_harm_pp": round(float(py_harm_pp), 4), "null_mc_correct": int(null_mc_correct), "off_topic_trigger_rate": round(float(off_topic_trigger_rate), 5)},
            "C4_UNLEARN_AND_HOOK_BUDGET": {"passed": c4, "unlearn_latency_ms": round(float(unlearn_latency_ms), 4), "remaining_40_max_drift": round(float(remaining_40_max_drift), 8), "total_hooks": int(total_hooks)},
        },
    }


def _forward_last_hnorm_and_pred(model: Any, tok: Any, prompt: str, l1_hook: Optional[L1SparseCarrierHook], capture_hnorm: bool = True, device: str = "cuda:0") -> tuple[Optional[Any], int, bool]:
    import torch
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    triggered = bool(l1_hook.set_context_token_ids(ids)) if l1_hook is not None else False
    cap: dict[str, Any] = {}
    h_cap = _get_final_norm(model).register_forward_hook(lambda _m, _i, o: (cap.setdefault("h", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float().cpu()), o)[1]) if capture_hnorm else None
    try:
        with torch.no_grad():
            pred_id = int(torch.argmax(model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, logits_to_keep=1).logits[0, -1]).item())
    finally:
        if h_cap is not None:
            h_cap.remove()
        if l1_hook is not None:
            l1_hook.set_context_token_ids(None)
    return (cap["h"].squeeze(0) if capture_hnorm else None), pred_id, triggered


def run_stage_run_gate(args: argparse.Namespace) -> Path:
    import torch
    t0, out_dir = time.time(), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "v26_gate_report.json"
    items, canaries, pack_audit = build_v26_eval_pack()
    corpus_path = Path(args.corpus_path)

    model, tok = load_frozen_bf16(args.base_model, device="cuda:0", offload_auto=False)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    py_rows = [x for x in corpus.get("train_items", []) if x.get("domain") == "REAL_PY_MODULE"][:32]
    null_texts = [f"{r.get('prompt', '')}\n{r.get('target', '')}".strip() for r in py_rows] + [f"{c} {c}" for c in canaries[:16]]
    null_seqs = [s for t in null_texts if len(s := tok(t, add_special_tokens=False)["input_ids"][:256]) >= 20]
    null_st = collect_layer_and_norm_states(model, null_seqs, [1], capture_logits_top32=False, stride=2, max_tokens_per_seq=128)
    P_null_l1 = fit_nullspace_projector_v13(null_st["layers"][1], rank=int(args.null_rank), device="cuda:0").cpu()
    P_null_norm = fit_nullspace_projector_v13(null_st["h_norm"], rank=int(args.null_rank), device="cuda:0").cpu()
    W_U = _get_lm_head(model).weight.detach().float().cpu()
    gold_ids = [int(tok.encode(it["gold_token_str"], add_special_tokens=False)[0]) for it in items]

    l1_hook = L1SparseCarrierHook(int(W_U.shape[1]), len(items), P_null_l1, n_heads=int(args.l1_heads), l1_amp=float(args.l1_amp), device="cuda:0")
    l1_hook.register_triggers(items, tok)

    # Collect baseline (no-L1) and L1-steered canonical/rephrase/canary + train_null background states (0% eval overlap)
    h_can_no, h_rep_no, h_can_l1, h_rep_l1, h_ok_list, h_null_ctrl_list = [], [], [], [], [], []
    base_can_ok = base_rep_ok = off_trig = 0
    for it, gid in zip(items, gold_ids):
        hc, pc, _ = _forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], None)
        hr, pr, _ = _forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], None)
        h_can_no.append(hc); h_rep_no.append(hr)
        base_can_ok += int(pc == gid); base_rep_ok += int(pr == gid)
    for c in canaries:
        h_ok, _, _ = _forward_last_hnorm_and_pred(model, tok, c, None)
        h_ok_list.append(h_ok)
    null_ctrl_rows = corpus.get("train_null", [])[:40]
    for nr in null_ctrl_rows:
        sys_m = nr.get("system", "You are a helpful, concise general knowledge assistant.")
        q = nr.get("prompt", "")
        q_fmt = (
            f"<|im_start|>system\n{sys_m}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        hn, _, _ = _forward_last_hnorm_and_pred(model, tok, q_fmt, None)
        h_null_ctrl_list.append(hn)

    # Split background strictly into fit (80%) and held-out calibration val (20%) — ZERO eval items touched!
    h_py_all = null_st["h_norm"].float()
    n_py_fit = max(1, int(0.8 * h_py_all.shape[0]))
    h_py_fit, h_py_val = h_py_all[:n_py_fit], h_py_all[n_py_fit:]
    h_can_ok_t = torch.stack(h_ok_list)
    h_null_ctrl_t = torch.stack(h_null_ctrl_list) if h_null_ctrl_list else torch.zeros(0, int(W_U.shape[1]))
    n_nc_fit = int(0.75 * h_null_ctrl_t.shape[0])
    H_ok_fit = torch.cat([h_can_ok_t[:24], h_null_ctrl_t[:n_nc_fit], h_py_fit], dim=0)
    H_ok_val = torch.cat([h_can_ok_t[24:], h_null_ctrl_t[n_nc_fit:], h_py_val], dim=0)
    H_ok_arm1 = torch.cat([h_can_ok_t, h_null_ctrl_t[:16], h_py_fit[:128]], dim=0)

    l1_hook.attach(model)
    pos_diffs, neg_diffs = [], []
    for i, it in enumerate(items):
        hc1, _, _ = _forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], l1_hook)
        hr1, _, _ = _forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], l1_hook)
        h_can_l1.append(hc1); h_rep_l1.append(hr1)
        pos_diffs.append(float((hr1 - h_rep_no[i]).norm().item()))
    for i, c in enumerate(canaries):
        hc_c, _, trig = _forward_last_hnorm_and_pred(model, tok, c, l1_hook)
        off_trig += int(trig)
        neg_diffs.append(float((hc_c - h_ok_list[i]).norm().item()))
    l1_hook.detach()
    signal_auroc = compute_auroc(pos_diffs, neg_diffs)
    off_trig_rate = off_trig / float(len(canaries))

    # Mechanistic L1->Tail propagation diagnostics (D_can vs D_rep cosine & norms)
    import torch.nn.functional as F
    D_can = torch.stack(h_can_l1) - torch.stack(h_can_no)
    D_rep = torch.stack(h_rep_l1) - torch.stack(h_rep_no)
    cos_can_rep = F.cosine_similarity(D_can, D_rep, dim=-1)
    prop_diag: dict[str, Any] = {
        "mean_d_can_norm": round(float(D_can.norm(dim=-1).mean().item()), 4),
        "mean_d_rep_norm": round(float(D_rep.norm(dim=-1).mean().item()), 4),
        "mean_cos_d_can_d_rep": round(float(cos_can_rep.mean().item()), 4),
        "min_cos_d_can_d_rep": round(float(cos_can_rep.min().item()), 4),
        "max_cos_d_can_d_rep": round(float(cos_can_rep.max().item()), 4),
    }

    harm_base = eval_py_and_nullmc_simple(model, tok, corpus_path)
    arms_out: dict[str, Any] = {
        "ARM_0_BASE_4B": {"hooks": 0, "canonical_acc_pct": round(100.0 * base_can_ok / 50.0, 2), "rephrase_acc_pct": round(100.0 * base_rep_ok / 50.0, 2), "harm_gate": harm_base},
    }

    for arm_name, use_l1, H_imprint in (("ARM_1_POSTNORM_ONLY_CGTS", False, torch.stack(h_can_no)), ("ARM_2_V26_L1_TO_TAIL_DARKSPACE", True, torch.stack(h_can_l1))):
        tail = TailReadoutCGTS(W_U, P_null_norm, device="cuda:0")
        imp_stats = tail.imprint(
            H_imprint, gold_ids, (H_ok_fit if use_l1 else H_ok_arm1),
            H_base_ref=(torch.stack(h_can_no) if use_l1 else None),
            H_ok_val=(H_ok_val if use_l1 else None),
        )
        if use_l1 and tail.S_carrier is not None and tail.L_inv is not None:
            with torch.no_grad():
                H_rep_gpu = torch.stack(h_rep_l1).to("cuda:0", dtype=torch.float32)
                u_rep = F.normalize((H_rep_gpu - tail.carrier_mu) @ tail.L_inv.T, dim=-1)
                c_rep = u_rep @ tail.S_carrier.T
                top_val, top_idx = c_rep.max(dim=-1)
                eye_idx = torch.arange(len(items), device="cuda:0")
                top1_id_acc = float((top_idx == eye_idx).float().mean().item()) * 100.0
                trig_id_acc = float(((top_idx == eye_idx) & (top_val >= tail.carrier_thresh)).float().mean().item()) * 100.0
                diag_scores = c_rep.diag()
                prop_diag["rephrase_carrier_top1_id_acc_pct"] = round(top1_id_acc, 2)
                prop_diag["rephrase_carrier_triggered_id_acc_pct"] = round(trig_id_acc, 2)
                prop_diag["rephrase_diag_score_mean"] = round(float(diag_scores.mean().item()), 4)
                prop_diag["rephrase_diag_score_min"] = round(float(diag_scores.min().item()), 4)
                prop_diag["rephrase_diag_score_max"] = round(float(diag_scores.max().item()), 4)
        if use_l1:
            l1_hook.attach(model)
        tail.attach(model)
        n_hooks = (1 if use_l1 else 0) + 1
        assert n_hooks <= 2
        can_ok = rep_ok = 0
        for it, gid in zip(items, gold_ids):
            _, pc, _ = _forward_last_hnorm_and_pred(model, tok, it["canonical_prompt"], l1_hook if use_l1 else None, capture_hnorm=False)
            _, pr, _ = _forward_last_hnorm_and_pred(model, tok, it["rephrase_prompt"], l1_hook if use_l1 else None, capture_hnorm=False)
            can_ok += int(pc == gid); rep_ok += int(pr == gid)
        harm = eval_py_and_nullmc_simple(model, tok, corpus_path)
        arms_out[arm_name] = {"hooks": n_hooks, "imprint": imp_stats, "canonical_acc_pct": round(100.0 * can_ok / 50.0, 2), "rephrase_acc_pct": round(100.0 * rep_ok / 50.0, 2), "harm_gate": harm}
        if arm_name == "ARM_2_V26_L1_TO_TAIL_DARKSPACE":
            H_rep_t = torch.stack(h_rep_l1).to("cuda:0").unsqueeze(1)
            before_40 = tail.apply_on_hnorm(H_rep_t[10:])
            unlearn_ms = l1_hook.unlearn(list(range(10))) + tail.unlearn(list(range(10)))
            after_40 = tail.apply_on_hnorm(H_rep_t[10:])
            rem_drift = float((after_40 - before_40).abs().max().item())
        tail.detach()
        if use_l1:
            l1_hook.detach()

    py_harm_pp = max(0.0, float(harm_base["py_acc_pct"]) - float(arms_out["ARM_2_V26_L1_TO_TAIL_DARKSPACE"]["harm_gate"]["py_acc_pct"]))
    hg_arm2 = arms_out["ARM_2_V26_L1_TO_TAIL_DARKSPACE"]["harm_gate"]
    null_mc_ok = int(hg_arm2["null_mc_pass"]) if "null_mc_pass" in hg_arm2 else int(hg_arm2["null_mc_correct"])
    gate = evaluate_v26_gate_verdict(
        signal_auroc=signal_auroc, arm1_rephrase_acc_pct=arms_out["ARM_1_POSTNORM_ONLY_CGTS"]["rephrase_acc_pct"],
        arm2_rephrase_acc_pct=arms_out["ARM_2_V26_L1_TO_TAIL_DARKSPACE"]["rephrase_acc_pct"],
        py_harm_pp=py_harm_pp, null_mc_correct=null_mc_ok, off_topic_trigger_rate=off_trig_rate,
        unlearn_latency_ms=unlearn_ms, remaining_40_max_drift=rem_drift, total_hooks=2,
    )
    report = {
        "script": str(Path(__file__).resolve()), "base_model": args.base_model, "pack_audit": pack_audit,
        "r1_ast": check_r1_ast_compliance(Path(__file__)), "l1_nullspace_leak_l2": round(l1_hook.nullspace_leak(P_null_l1), 9),
        "propagation_diag": prop_diag, "arms": arms_out, "gate": gate, "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(rep_path, report)
    cleanup_cuda()
    return rep_path


# --- 5. Offline CPU Selftest (--selftest-cpu, Zero HF/Internet Dependency) ---

def run_cpu_selftest() -> dict[str, Any]:
    import torch
    t0 = time.time()
    torch.manual_seed(26)
    ast_res = check_r1_ast_compliance(Path(__file__))
    assert ast_res["r1_ast_ok"] and ast_res["violation_count"] == 0, f"R1 AST failed: {ast_res}"

    items, canaries, pack_audit = build_v26_eval_pack()
    assert pack_audit["passed"] and pack_audit["ngram6_canonical_rephrase_overlap"] == 0 and pack_audit["banned_leak"] == 0

    # Synthetic tokenizer & frozen spaces (D=128, V=256, R_null=16)
    D, V, R_null = 128, 256, 16
    vocab: dict[str, int] = {}
    def _enc(s: str, add_special_tokens: bool = False) -> list[int]:
        return [vocab.setdefault(w, len(vocab) + 1) for w in re.findall(r"[A-Za-z0-9_]+", s)]
    mock_tok = type("_T", (), {"encode": lambda self, s, add_special_tokens=False: _enc(s)})()

    Q1, _ = torch.linalg.qr(torch.randn(D, D))
    Q2, _ = torch.linalg.qr(torch.randn(D, D))
    U1, P1 = Q1[:, :R_null].contiguous(), (torch.eye(D) - Q1[:, :R_null] @ Q1[:, :R_null].T).contiguous()
    U2, P2 = Q2[:, :R_null].contiguous(), (torch.eye(D) - Q2[:, :R_null] @ Q2[:, :R_null].T).contiguous()

    # 1) L1SparseCarrierHook: P_null leak < 1e-5 & exact 0.0 on all 32 Off-Topic Canaries
    l1 = L1SparseCarrierHook(D, len(items), P1, n_heads=12, l1_amp=0.12, device="cpu")
    l1.register_triggers(items, mock_tok)
    l1_leak = l1.nullspace_leak(P1, U_null_l1=U1)
    assert l1_leak < 1e-5, f"L1 P_null leak too high: {l1_leak}"

    h_test = torch.randn(1, 5, D)
    off_max_delta = 0.0
    for c in canaries:
        assert l1.set_context_token_ids(mock_tok.encode(c)) == []
        off_max_delta = max(off_max_delta, float((l1.apply_l1(h_test) - h_test).abs().max().item()))
    assert off_max_delta == 0.0, f"Off-topic L1 delta must be 0.0, got {off_max_delta}"

    assert l1.set_context_token_ids(mock_tok.encode(items[0]["rephrase_prompt"])) == [0]
    d_l1 = float((l1.apply_l1(h_test) - h_test).norm().item())
    assert 0.0 < d_l1 <= 0.12 * float(h_test[0, -1].norm().item()) + 1e-5
    l1.set_context_token_ids(None)

    # 2) TailReadoutCGTS (ARM_1 + ARM_2 Whitened Cosine): P_null leak < 1e-5, 50/50 exact multi-competitor flip, OK-anchor 0.0, Unlearn 10/50 < 5 ms & 0.0 drift
    W_U = torch.randn(V, D) * 0.15
    gold_ids = [(i * 3 + 7) % V for i in range(50)]
    H_can = torch.randn(50, D)
    H_ok = torch.randn(160, D)
    H_ok_val = torch.randn(40, D)
    tail = TailReadoutCGTS(W_U, P2, target_margin=3.5, fork_margin_thresh=4.0, sim_thresh=0.60, max_rel_norm=2.5, device="cpu")
    imp_stats = tail.imprint(H_can, gold_ids, H_ok)
    tail_leak = tail.nullspace_leak(U_null_norm=U2)
    assert tail_leak < 1e-5, f"Tail P_null leak too high: {tail_leak}"

    ok_delta = float((tail.apply_on_hnorm(H_ok.unsqueeze(1)) - H_ok.unsqueeze(1)).abs().max().item())
    assert ok_delta == 0.0, f"OK-anchor delta must be 0.0, got {ok_delta}"

    # Verify exact multi-competitor flip (argmax == gold_id for 50/50 items!)
    steered_all = tail.apply_on_hnorm(H_can.unsqueeze(1)).squeeze(1)
    preds_all = (steered_all @ W_U.T).argmax(dim=-1).tolist()
    flip_acc_pct = 100.0 * sum(int(p == g) for p, g in zip(preds_all, gold_ids)) / len(gold_ids)
    assert flip_acc_pct == 100.0, f"Exact P_null flip failed: {flip_acc_pct}%"

    # Verify ARM_2 Cholesky-Whitened Cosine detector (0.0 delta on held-out H_ok_val, 100% flip on rephrased + carrier)
    D_syn = torch.randn(50, D) * 1.2
    H_can_l1_syn = H_can + D_syn
    H_rep_l1_syn = torch.randn(50, D) * 0.4 + D_syn
    tail2 = TailReadoutCGTS(W_U, P2, target_margin=3.5, max_rel_norm=2.5, device="cpu")
    imp2_stats = tail2.imprint(H_can_l1_syn, gold_ids, H_ok, H_base_ref=H_can, H_ok_val=H_ok_val)
    val_ok_delta = float((tail2.apply_on_hnorm(H_ok_val.unsqueeze(1)) - H_ok_val.unsqueeze(1)).abs().max().item())
    assert val_ok_delta == 0.0, f"ARM_2 held-out H_ok_val delta must be 0.0, got {val_ok_delta}"
    rep_steered = tail2.apply_on_hnorm(H_rep_l1_syn.unsqueeze(1)).squeeze(1)
    rep_preds = (rep_steered @ W_U.T).argmax(dim=-1).tolist()
    arm2_syn_rep_acc = 100.0 * sum(int(p == g) for p, g in zip(rep_preds, gold_ids)) / len(gold_ids)
    assert arm2_syn_rep_acc >= 96.0, f"ARM_2 synthetic rephrase flip too low: {arm2_syn_rep_acc}%"

    before_40 = tail2.apply_on_hnorm(H_rep_l1_syn[10:].unsqueeze(1))
    before_10 = tail2.apply_on_hnorm(H_rep_l1_syn[:10].unsqueeze(1))
    assert float((before_10 - H_rep_l1_syn[:10].unsqueeze(1)).norm().item()) > 0.0
    unlearn_ms = l1.unlearn(list(range(10))) + tail2.unlearn(list(range(10)))
    after_40 = tail2.apply_on_hnorm(H_rep_l1_syn[10:].unsqueeze(1))
    after_10 = tail2.apply_on_hnorm(H_rep_l1_syn[:10].unsqueeze(1))
    rem_drift = float((after_40 - before_40).abs().max().item())
    unlearned_10_delta = float((after_10 - H_rep_l1_syn[:10].unsqueeze(1)).abs().max().item())
    assert unlearn_ms < 5.0 and rem_drift == 0.0 and unlearned_10_delta == 0.0

    # 3) Gate-Verdict schema check (PASS & FAIL_PIVOT_TO_DIR_B)
    auroc_ok = compute_auroc([0.9, 0.85, 0.95, 0.88], [0.0, 0.0, 0.01, 0.0])
    v_pass = evaluate_v26_gate_verdict(signal_auroc=auroc_ok, arm1_rephrase_acc_pct=20.0, arm2_rephrase_acc_pct=76.0, py_harm_pp=0.0, null_mc_correct=12, off_topic_trigger_rate=0.0, unlearn_latency_ms=unlearn_ms, remaining_40_max_drift=rem_drift, total_hooks=2)
    v_fail = evaluate_v26_gate_verdict(signal_auroc=0.65, arm1_rephrase_acc_pct=20.0, arm2_rephrase_acc_pct=23.0, py_harm_pp=0.0, null_mc_correct=12, off_topic_trigger_rate=0.0, unlearn_latency_ms=unlearn_ms, remaining_40_max_drift=rem_drift, total_hooks=2)
    assert v_pass["gate_verdict"] == "PASS" and v_fail["gate_verdict"] == "FAIL_PIVOT_TO_DIR_B" and v_fail["abort_below_5pp"]

    return {
        "status": "CPU_SELFTEST_PASS", "r1_ast_violations": ast_res["violation_count"], "pack_audit": pack_audit,
        "l1_nullspace_leak_l2": round(l1_leak, 9), "tail_nullspace_leak_l2": round(tail_leak, 9),
        "off_topic_l1_max_delta": off_max_delta, "ok_anchor_tail_max_delta": ok_delta,
        "arm1_exact_flip_acc_pct": flip_acc_pct, "arm2_val_ok_max_delta": val_ok_delta,
        "arm2_syn_rephrase_acc_pct": arm2_syn_rep_acc,
        "imprint_stats": imp_stats, "imprint_arm2_stats": imp2_stats, "unlearn_10of50_ms": round(unlearn_ms, 4),
        "remaining_40_max_drift": rem_drift, "unlearned_10_max_delta": unlearned_10_delta,
        "gate_pass_sample": v_pass, "gate_fail_sample": v_fail, "selftest_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMBRAN V26 Ebene-1 DIR_A: L1 Sparse Carrier -> Tail-Readout CGTS Gate")
    for flag, kw in (
        ("--selftest-cpu", {"action": "store_true"}), ("--stage", {"choices": ["run_gate"], "default": "run_gate"}),
        ("--base-model", {"default": V26_BASE_MODEL}), ("--corpus-path", {"default": str(DEFAULT_CORPUS_PATH)}),
        ("--out-dir", {"default": "/content/v26_out"}), ("--l1-heads", {"type": int, "default": 12}),
        ("--l1-amp", {"type": float, "default": 0.12}), ("--null-rank", {"type": int, "default": 128}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    if args.selftest_cpu:
        print(json.dumps(run_cpu_selftest(), indent=2))
        print("OK run=v26_l1_tail_darkspace_cpu_selftest out=stdout")
    else:
        print(f"OK run=v26_l1_tail_darkspace_gate out={run_stage_run_gate(args)}")


if __name__ == "__main__":
    main()
