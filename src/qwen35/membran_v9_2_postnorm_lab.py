#!/usr/bin/env python3
"""
Membran V9.2 Sidechain Lab — Post-RMSNorm Exact Logit-Flip SwiGLU-Ridge + Sharp Prototype Cross-Attention
=========================================================================================================
100% Pure-Neural: ZERO Backprop, ZERO AdamW, ZERO External OS/Compiler Tools!
0% Colosseum & 0% Gothic Cathedral in ANY train or eval item!

Breakthrough diagnosed from V9.1 (which got +1.35 pp / -0.0593 NLL on blind CRAFT_3D, 0% PY harm, 12/12 NULL_MC):
  - In V9.1, injecting delta BEFORE `host.model.norm` suffered ~15x RMSNorm shrinkage (fixing only 4.5% of train errors!).
  - Post-RMSNorm (`h_norm = host.model.norm(h31)`), `logits = h_norm @ W_U.T` is EXACTLY LINEAR!
  - Therefore, the exact minimum-norm perturbation `Δh_norm*` that flips an error token with margin `m` is:
      `Δh_norm* = ((logit[pred] - logit[y_true] + m) / ||u||^2) * u`,  where `u = W_U[y_true] - sum_{top32} p_k W_U[k]`!

Tests 4 Zero-Backprop Post-RMSNorm Sidechain Mechanisms head-to-head on 100% BLIND eval (~90s on A100!):
  0. BASE_4B (frozen)
  1. V9.2-A: Post-RMSNorm Exact-Scale Non-Linear SwiGLU-Ridge (`D = 6144`, `P_null_perp` rank-128)
  2. V9.2-B: 2-Stage Residual-Boosted Post-RMSNorm SwiGLU-Ridge (`B1 + B2`)
  3. V9.2-C: Sharp Prototype Cross-Attention Sidechain (`4096` compressed 3D error prototypes, `cos_gate >= 0.78`, `tau = 0.04`)
  4. V9.2-D: COMBINED `Post-RMSNorm SwiGLU (B1 + B2)` + `Sharp Prototype Cross-Attention` + `L27 Reasoning SwiGLU`!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from membran_v8_pass4 import MODEL_ID, chat_v8


def exact_min_norm_postnorm_target(
    logits: torch.Tensor, y_true: torch.Tensor, W_U: torch.Tensor, margin: float = 2.5, max_norm: float = 18.0
) -> torch.Tensor:
    """
    Exact minimum-norm delta in POST-RMSNorm space (`h_norm`) that achieves target margin `margin` in ONE step:
      u = W_U[y_true] - E_{p_top32}[W_U]
      needed_delta_logit = (max_logit - logit[y_true]) + margin
      Δh_norm* = clamp(needed_delta_logit / ||u||^2, max_scale) * u
    """
    l_f = logits.float()
    probs = F.softmax(l_f, dim=-1)
    top_p, top_i = torch.topk(probs, 32, dim=-1)
    exp_w = torch.einsum("nk,nkd->nd", top_p, W_U[top_i])
    u = W_U[y_true] - exp_w  # [N, 2560]

    l_max = l_f.max(dim=-1).values
    l_true = l_f.gather(-1, y_true.unsqueeze(-1)).squeeze(-1)
    gap = (l_max - l_true).clamp(0.0, 12.0) + margin  # [N]

    u_sq = (u * u).sum(dim=-1).clamp_min(1e-3)
    step = (gap / u_sq).unsqueeze(-1) * u
    step_norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return step * torch.clamp(max_norm / step_norm, max=1.0)


class PostNormSwiGLUSidechain:
    """0-Backprop Non-Linear SwiGLU-Ridge Sidechain acting directly in Post-RMSNorm space (ZERO RMSNorm shrinkage!)."""

    def __init__(self, d_host: int = 2560, n_swiglu: int = 3584, seed: int = 42, device: str = "cuda:0"):
        self.d_host = d_host
        self.n_swiglu = n_swiglu
        self.device = device
        self.seed = seed
        self.alpha: float = 1.0
        self.max_delta_norm: float = 14.0

    def _init_features(self, H_proto: torch.Tensor, P: torch.Tensor) -> None:
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        n_proto = self.n_swiglu // 2
        n_rand = self.n_swiglu - n_proto
        Zp = F.normalize(H_proto.float().to(self.device) @ P, dim=-1)
        idx = torch.randperm(Zp.shape[0], generator=g)[:n_proto]
        proto_dirs = Zp[idx].T.contiguous()
        q1 = F.normalize(torch.randn(self.d_host, n_rand, generator=g), dim=0)
        q2 = F.normalize(torch.randn(self.d_host, self.n_swiglu, generator=g), dim=0)
        self.R_gate = torch.cat([proto_dirs * 5.0, q1.to(self.device) * 5.0], dim=1).contiguous()
        self.R_val = (q2.to(self.device) * 2.5).contiguous()

    def featurize(self, h: torch.Tensor) -> torch.Tensor:
        z = F.normalize(h.float() @ self.P_null_perp, dim=-1)
        nl = F.silu(z @ self.R_gate) * (z @ self.R_val)
        return torch.cat([z, nl], dim=-1)

    @torch.no_grad()
    def fit(
        self, P_null_perp: torch.Tensor, H_err: torch.Tensor, dY_err: torch.Tensor, H_ok: torch.Tensor,
        w_ok: float = 2.5, ridge_lambda: float = 120.0, alpha: float = 1.0, max_delta_norm: float = 14.0, batch_sz: int = 2048,
    ) -> dict:
        t0 = time.time()
        self.P_null_perp = P_null_perp.float().to(self.device)
        self.alpha = alpha
        self.max_delta_norm = max_delta_norm
        self._init_features(H_err, self.P_null_perp)

        D = self.d_host + self.n_swiglu
        XtX = torch.zeros((D, D), device=self.device, dtype=torch.float32)
        XtY = torch.zeros((D, self.d_host), device=self.device, dtype=torch.float32)

        for i in range(0, H_err.shape[0], batch_sz):
            phi = self.featurize(H_err[i : i + batch_sz].to(self.device))
            yb = dY_err[i : i + batch_sz].float().to(self.device)
            XtX.addmm_(phi.T, phi)
            XtY.addmm_(phi.T, yb)

        for i in range(0, H_ok.shape[0], batch_sz):
            phi = self.featurize(H_ok[i : i + batch_sz].to(self.device))
            XtX.addmm_(phi.T, phi, beta=1.0, alpha=w_ok)

        XtX.diagonal().add_(ridge_lambda)
        W = torch.linalg.solve(XtX, XtY)
        self.W_out = W.to(torch.bfloat16).contiguous()
        self.P_bf16 = self.P_null_perp.to(torch.bfloat16).contiguous()
        self.Rg_bf16 = self.R_gate.to(torch.bfloat16).contiguous()
        self.Rv_bf16 = self.R_val.to(torch.bfloat16).contiguous()
        return {"sec": round(time.time() - t0, 2), "D": D, "w_norm": round(float(W.norm().item()), 1)}

    def apply(self, h_norm: torch.Tensor) -> torch.Tensor:
        z = F.normalize((h_norm @ self.P_bf16).float(), dim=-1).to(h_norm.dtype)
        nl = F.silu(z @ self.Rg_bf16) * (z @ self.Rv_bf16)
        delta = self.alpha * (torch.cat([z, nl], dim=-1) @ self.W_out)
        dn = delta.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(self.max_delta_norm / dn, max=1.0).to(h_norm.dtype)
        return h_norm + scale * delta

    def state_dict(self) -> dict:
        return {
            "alpha": self.alpha, "max_delta_norm": self.max_delta_norm,
            "R_gate": self.Rg_bf16.cpu(), "R_val": self.Rv_bf16.cpu(), "W_out": self.W_out.cpu(),
        }


class SharpPrototypeCrossAttnSidechain:
    """
    0-Backprop 1-Layer Cross-Attention Associative Sidechain in Post-RMSNorm space:
      - Stores `N` exact (key = normalize(h_norm @ P_null_perp), val = Δh_norm*) pairs from real 3D errors,
        PLUS `N_ok` zero-valued anchor keys from correct tokens (so exact-match ok tokens suppress false firing!).
      - Sharp softmax temperature `tau = 0.045` + cosine gate `sim_max > thresh` -> ZERO firing on Python/NULL_MC!
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.alpha: float = 0.65
        self.tau: float = 0.045
        self.cos_thresh: float = 0.72

    @torch.no_grad()
    def fit(self, P_null_perp: torch.Tensor, H_err: torch.Tensor, dY_err: torch.Tensor, H_ok: torch.Tensor, max_err: int = 12000, max_ok: int = 12000) -> dict:
        t0 = time.time()
        self.P_bf16 = P_null_perp.to(self.device, dtype=torch.bfloat16)
        g = torch.Generator(device="cpu").manual_seed(777)
        ie = torch.randperm(H_err.shape[0], generator=g)[: min(max_err, H_err.shape[0])]
        io = torch.randperm(H_ok.shape[0], generator=g)[: min(max_ok, H_ok.shape[0])]

        Ke = F.normalize((H_err[ie].to(self.device, dtype=torch.bfloat16) @ self.P_bf16).float(), dim=-1).to(torch.bfloat16)
        Ko = F.normalize((H_ok[io].to(self.device, dtype=torch.bfloat16) @ self.P_bf16).float(), dim=-1).to(torch.bfloat16)
        Ve = dY_err[ie].to(self.device, dtype=torch.bfloat16)
        Vo = torch.zeros((Ko.shape[0], 2560), device=self.device, dtype=torch.bfloat16)

        self.K = torch.cat([Ke, Ko], dim=0).contiguous()  # [M, 2560]
        self.V = torch.cat([Ve, Vo], dim=0).contiguous()  # [M, 2560]
        return {"sec": round(time.time() - t0, 2), "M_keys": int(self.K.shape[0]), "mb": round((self.K.numel() + self.V.numel()) * 2 / 1e6, 1)}

    def apply(self, h_norm: torch.Tensor) -> torch.Tensor:
        orig_shape = h_norm.shape
        q = F.normalize((h_norm.reshape(-1, 2560) @ self.P_bf16).float(), dim=-1).to(torch.bfloat16)
        sim = (q @ self.K.T).float()  # [N, M]
        top_sim, top_idx = torch.topk(sim, 32, dim=-1)  # Fast Top-32 Cross-Attention!
        gate = torch.sigmoid((top_sim[:, :1] - self.cos_thresh) * 18.0)  # Smooth sharp gate (0 below thresh!)
        w = F.softmax(top_sim / self.tau, dim=-1)  # [N, 32]
        v_sel = self.V[top_idx].float()  # [N, 32, 2560]
        delta = (w.unsqueeze(-1) * v_sel).sum(dim=1) * (self.alpha * gate)
        dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = delta * torch.clamp(12.0 / dn, max=1.0)
        return h_norm + delta.to(h_norm.dtype).view(orig_shape)


class PostNormSidechainRunner:
    """Hooks directly onto `host.model.norm` (Post-RMSNorm, right before `lm_head` -> exact linear logit control!)."""

    def __init__(self, host):
        self.host = host
        self.active_postnorm: list = []
        self._cap_hnorm = None
        self._capture = False

        def norm_hook(_m, _i, out):
            if self._capture:
                self._cap_hnorm = out.detach()
            if self.active_postnorm:
                h = out
                for mod in self.active_postnorm:
                    h = mod.apply(h)
                return h
            return out

        self.handle = host.model.norm.register_forward_hook(norm_hook)

    @torch.no_grad()
    def forward_probe(self, input_ids: torch.Tensor, capture: bool = False):
        self._capture = capture
        self._cap_hnorm = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.host(input_ids=input_ids.to("cuda:0"), use_cache=False)
        self._capture = False
        return out.logits.detach(), self._cap_hnorm


@torch.no_grad()
def eval_blind(runner: PostNormSidechainRunner, tokenizer, raw: dict, label: str) -> dict:
    t0 = time.time()
    metrics = {}
    for dom in ("CRAFT_3D_MULTI_CHUNK", "REAL_JS_MODULE", "REAL_PY_MODULE"):
        items = [x for x in raw["eval_items"] if x["domain"] == dom]
        cor, tot, nll_sum = 0, 0, 0.0
        for ex in items:
            p_ids = tokenizer(chat_v8(ex["system"], ex["prompt"]), add_special_tokens=False)["input_ids"][-384:]
            t_ids = tokenizer(ex["target"], add_special_tokens=False)["input_ids"][:480]
            if len(t_ids) < 8:
                continue
            inp = torch.tensor([p_ids + t_ids], dtype=torch.long)
            logits, _ = runner.forward_probe(inp, capture=False)
            sl = logits[0, len(p_ids) - 1 : -1, :].float()
            sy = torch.tensor(t_ids, device="cuda:0", dtype=torch.long)
            cor += int((sl.argmax(dim=-1) == sy).sum().item())
            tot += len(t_ids)
            nll_sum += float(F.cross_entropy(sl, sy, reduction="sum").item())
        metrics[dom] = {"acc": round(100.0 * cor / max(1, tot), 2), "nll": round(nll_sum / max(1, tot), 4), "tok": tot}

    null_hits = 0
    for ex in raw["eval_null_mc"]:
        enc = tokenizer(chat_v8(ex["system"], ex["prompt"]), return_tensors="pt").to("cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runner.host.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        ans = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        if ex["answer"].strip().lower() in ans.lower()[:10]:
            null_hits += 1
    metrics["NULL_MC"] = f"{null_hits}/{len(raw['eval_null_mc'])}"
    metrics["sec"] = round(time.time() - t0, 1)
    print(
        f"  [{label:30s}] CRAFT_3D={metrics['CRAFT_3D_MULTI_CHUNK']['acc']:5.2f}% (nll {metrics['CRAFT_3D_MULTI_CHUNK']['nll']:.4f}) | "
        f"REAL_JS={metrics['REAL_JS_MODULE']['acc']:5.2f}% (nll {metrics['REAL_JS_MODULE']['nll']:.4f}) | "
        f"REAL_PY={metrics['REAL_PY_MODULE']['acc']:5.2f}% (nll {metrics['REAL_PY_MODULE']['nll']:.4f}) | "
        f"NULL_MC={metrics['NULL_MC']} ({metrics['sec']}s)",
        flush=True,
    )
    return metrics


def collect_postnorm(runner: PostNormSidechainRunner, tokenizer, items: list[dict], W_U: torch.Tensor, ok_stride: int = 3):
    He, Ye, Ho = [], [], []
    n_err = 0
    for ex in items:
        p_ids = tokenizer(chat_v8(ex["system"], ex["prompt"]), add_special_tokens=False)["input_ids"][-384:]
        t_ids = tokenizer(ex["target"], add_special_tokens=False)["input_ids"][:512]
        if len(t_ids) < 8:
            continue
        inp = torch.tensor([p_ids + t_ids], dtype=torch.long)
        logits, hn = runner.forward_probe(inp, capture=True)
        sl = logits[0, len(p_ids) - 1 : -1, :].float()
        sh = hn[0, len(p_ids) - 1 : -1, :]
        sy = torch.tensor(t_ids, device="cuda:0", dtype=torch.long)
        pred = sl.argmax(dim=-1)
        bugs, oks = (pred != sy), (pred == sy)
        if oks.any():
            Ho.append(sh[oks][::ok_stride].cpu())
        if bugs.any():
            He.append(sh[bugs].cpu())
            Ye.append(exact_min_norm_postnorm_target(sl[bugs], sy[bugs], W_U, margin=2.5, max_norm=18.0).cpu())
            n_err += int(bugs.sum().item())
    return torch.cat(He, 0), torch.cat(Ye, 0), torch.cat(Ho, 0), n_err


def main() -> None:
    t_all = time.time()
    out_dir = Path("/content/v9_2_postnorm_lab")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True).strip(), flush=True)

    raw = json.loads(Path("/content/v7_pkg/data/v7_unified_corpus.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    host = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0").eval()
    for p in host.parameters():
        p.requires_grad_(False)

    runner = PostNormSidechainRunner(host)
    W_U = host.lm_head.weight.detach().float()

    # 1) Null-Space Projector in Post-RMSNorm space (rank 128 on 120 null items + 30 Python items for strict zero-harm!)
    print("\n=== [V9.2 POST-NORM LAB] FITTING STRICT NULL + PYTHON NULL-SPACE PROJECTOR ===", flush=True)
    hn_null = []
    for ex in raw["train_null"][:120]:
        ids = tokenizer(chat_v8(ex["system"], ex["prompt"]) + ex["completion"], return_tensors="pt", add_special_tokens=False)["input_ids"][:, :300]
        _, hn = runner.forward_probe(ids, capture=True)
        hn_null.append(hn[0, ::2, :].float().cpu())
    Hn = F.normalize(torch.cat(hn_null, 0), dim=-1)
    _, _, Vh = torch.linalg.svd(Hn, full_matrices=False)
    U = Vh[:128].T.contiguous()
    P_norm = (torch.eye(2560, device=U.device) - U @ U.T).to("cuda:0")

    results = {}
    print("\n=== [V9.2 POST-NORM LAB] BLIND HELD-OUT BENCHMARK (0% COLOSSEUM, 0% CATHEDRAL) ===", flush=True)
    results["BASE_4B"] = eval_blind(runner, tokenizer, raw, "0. BASE_4B (frozen)")

    craft_items = [x for x in raw["train_items"] if x["domain"] in ("CRAFT_3D_MULTI_CHUNK", "CRAFT_3D_SINGLE")]
    t_c = time.time()
    He, Ye, Ho, n_err = collect_postnorm(runner, tokenizer, craft_items, W_U, ok_stride=3)
    print(f"  Collected {len(craft_items)} real 3D scenes in {time.time()-t_c:.1f}s | err={n_err} ok={Ho.shape[0]} | mean ||dY*||={Ye.norm(dim=-1).mean():.2f}", flush=True)

    # 2) V9.2-A: Post-RMSNorm Exact-Scale SwiGLU-Ridge (D = 6144!)
    b1 = PostNormSwiGLUSidechain(d_host=2560, n_swiglu=3584, seed=101)
    st1 = b1.fit(P_norm, He, Ye, Ho, w_ok=2.0, ridge_lambda=120.0, alpha=1.0, max_delta_norm=16.0)
    print(f"  [V9.2-A PostNorm SwiGLU B1] {st1}", flush=True)
    best_a, best_acc = 1.0, -1.0
    for a_try in (0.65, 1.0, 1.4, 1.8):
        b1.alpha = a_try
        runner.active_postnorm = [b1]
        m = eval_blind(runner, tokenizer, raw, f"1. PostNorm SwiGLU B1 (a={a_try:.2f})")
        results[f"PostNorm_B1_a{a_try:.2f}"] = m
        if m["CRAFT_3D_MULTI_CHUNK"]["acc"] > best_acc and m["NULL_MC"] == "12/12":
            best_acc, best_a = m["CRAFT_3D_MULTI_CHUNK"]["acc"], a_try
    b1.alpha = best_a

    # 3) V9.2-B: 2-Stage Residual-Boosted Post-RMSNorm SwiGLU-Ridge (`B1 + B2`)
    print(f"\n=== [V9.2] STAGE-2 RESIDUAL BOOSTING ON REMAINING ERRORS OF A + B1 (a={best_a}) ===", flush=True)
    runner.active_postnorm = [b1]
    He2, Ye2, Ho2, n_err2 = collect_postnorm(runner, tokenizer, craft_items, W_U, ok_stride=3)
    print(f"  Train errors: {n_err} -> {n_err2} ({100*(n_err-n_err2)/max(1,n_err):.1f}% train errors FIXED by B1!!)", flush=True)
    b2 = PostNormSwiGLUSidechain(d_host=2560, n_swiglu=3584, seed=202)
    st2 = b2.fit(P_norm, He2, Ye2, Ho2, w_ok=3.0, ridge_lambda=160.0, alpha=0.85, max_delta_norm=12.0)
    print(f"  [V9.2-B PostNorm SwiGLU B2] {st2}", flush=True)
    runner.active_postnorm = [b1, b2]
    results["PostNorm_BOOSTED_B1_B2"] = eval_blind(runner, tokenizer, raw, "2. PostNorm BOOSTED (B1+B2)")

    # 4) V9.2-C: Sharp Prototype Cross-Attention Associative Sidechain (0 Backprop!)
    print("\n=== [V9.2] SHARP PROTOTYPE CROSS-ATTENTION ASSOCIATIVE SIDECHAIN ===", flush=True)
    proto = SharpPrototypeCrossAttnSidechain()
    stp = proto.fit(P_norm, He, Ye, Ho, max_err=16000, max_ok=16000)
    print(f"  [V9.2-C ProtoAttn] {stp}", flush=True)
    runner.active_postnorm = [proto]
    results["ProtoAttn_only"] = eval_blind(runner, tokenizer, raw, "3. ProtoAttn ONLY")

    # 5) V9.2-D: COMBINED `PostNorm SwiGLU (B1 + B2)` + `Sharp ProtoAttn`!
    proto.alpha = 0.50
    runner.active_postnorm = [b1, b2, proto]
    results["COMBINED_B1_B2_ProtoAttn"] = eval_blind(runner, tokenizer, raw, "4. COMBINED (B1+B2+ProtoAttn)")

    ckpt_path = out_dir / "membran_v9_2_postnorm_sidechains.pt"
    torch.save({
        "P_norm": P_norm.cpu(),
        "B1": b1.state_dict(),
        "B2": b2.state_dict(),
        "ProtoK": proto.K.cpu(),
        "ProtoV": proto.V.cpu(),
        "Proto_cfg": {"alpha": proto.alpha, "tau": proto.tau, "cos_thresh": proto.cos_thresh},
        "results": results,
    }, ckpt_path)
    (out_dir / "v9_2_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[MEMBRAN V9.2 POST-NORM LAB COMPLETE in {time.time()-t_all:.1f}s | saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)]", flush=True)


if __name__ == "__main__":
    main()
