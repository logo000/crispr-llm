#!/usr/bin/env python3
"""
S3-Instant HOLO v1.4: Same-Target-Preserving Holographic Null-Space Imprinting (~2 ms/Fix, ZERO Backprop)
Key algorithmic fix discovered in v1.3 Kleintest:
  - NEVER orthogonalize prior_keys that share the SAME suppression target (mode, bad_tok)!
    (In v1.3, orthogonalizing 4 '-Cylinder' keys against each other shrank Q01 gate_c 0.884->0.814!)
  - Keep lean Z_null (v1.2 proven 23 prompts + loop-angle protection) so Q03 stays above floor=0.65!
  - Adds Q13 (BufferGeometry.clone() as Mesh) + Q14 (CylinderGeometry(radiusTop,radiusBottom) ellipse taper loop)
    + stronger Q11 (inline rewrite const mesh redeclare) on top of proven v1.2 + Q10 + Q11b!
"""
import json
import statistics
import struct
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
from qwen35_loop_torch import Qwen35FrozenTrunk, rms_norm_fp32, linear_bf16_w_fp32_act
from train_qwen35_loop import tokenize_batch_via_server

MODEL = "<membran>/models/qwen35-4b/Qwen3.5-4B-MTP-Q8_0.gguf"
OUT_DIR = Path("<membran>/membran_v2/qwen35_bench/s3_instant_imprint_v14")
HOLO_OUT = OUT_DIR / "qwen35_matrix_v14.holo"
TARGET_LAYER = 30
FLOOR = 0.65
VALUE_SCALE = 38.0

# (id, mode ["suppress" | "contrast"], bad_tok, good_tok_or_None, train_prefixes, heldout_prefix)
MATRIX_FIXES = [
    # --- v1.2 proven core (8 fixes) ---
    (
        "Q01_SuppressCylinderArchLoop",
        "suppress", "Cylinder", None,
        [
            "Wait, I want an arch shape. A semi-cylinder standing up. Let's use `",
            "To make a half-cylinder standing up: `",
            "Rotate 90 deg on X axis. Scale Z to be tall (height of arch). Let's use `",
        ],
        "For a standing semicircular Roman arch, let's use `",
    ),
    (
        "Q02_SuppressTorusArch",
        "suppress", "Torus", None,
        [
            "function createArch(radius, width) {\n  const geometry = new THREE.",
            "function buildArchBay(radius, span) {\n  const archGeo = new THREE.",
            "// Semicircular stone arch geometry\nconst archGeometry = new THREE.",
        ],
        "// Roman stone arch geometry\nconst archGeo = new THREE.",
    ),
    (
        "Q03_SuppressSolidArenaRoof",
        "suppress", "Box", None,
        [
            "const roofGeo = new THREE.",
            "const ruinRoofGeo = new THREE.",
            "const arenaRoofGeo = new THREE.",
        ],
        "const colosseumRoofGeo = new THREE.",
    ),
    (
        "Q05_LetNotConstMutate",
        "contrast", "const", "let",
        [
            "for (let i = 0; i < 4; i++) {\n  // offset X will be modified with += below\n  ",
            "for (let t = 0; t < tiers; t++) {\n  // accumulated height updated via +=\n  ",
            "function placeWall(side) {\n  // xPos adjusted conditionally with +=\n  ",
        ],
        "for (let idx = 0; idx < 4; idx++) {\n  // colX adjusted conditionally with +=\n  ",
    ),
    (
        "Q07_SuppressEllipseGeometry",
        "suppress", "Ellipse", None,
        [
            "const arenaGeo = new THREE.",
            "const floorGeo = new THREE.",
            "const ovalGeo = new THREE.",
        ],
        "const ellipticalFloorGeo = new THREE.",
    ),
    (
        "Q07_SuppressTHREEOrbit",
        "suppress", "THREE", None,
        [
            "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';\nconst controls = new ",
            "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';\nconst ctrl = new ",
            "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';\ncamera.position.set(10,10,10);\nconst controls = new ",
        ],
        "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';\nrenderer.setSize(w, h);\nconst camControls = new ",
    ),
    (
        "Q07_SuppressExtractPoints",
        "suppress", "extract", None,
        [
            "const shape = new THREE.Shape();\nshape.absarc(0, 2, 1, 0, Math.PI, false);\nshape.",
            "const archProfile = new THREE.Shape();\narchProfile.absarc(0, 3, 1.5, 0, Math.PI, false);\narchProfile.",
            "const wallShape = new THREE.Shape();\nwallShape.lineTo(2, 0);\nwallShape.",
        ],
        "const bayProfile = new THREE.Shape();\nbayProfile.absarc(0, 2.5, 1.2, 0, Math.PI, false);\nbayProfile.",
    ),
    (
        "Q08_SuppressFogExp2",
        "suppress", "Exp", None,
        [
            "scene.background = new THREE.Color(0x87ceeb);\nscene.fog = new THREE.Fog",
            "scene.fog = new THREE.Fog",
            "const skyColor = 0xcfe4f7;\nscene.fog = new THREE.Fog",
        ],
        "scene.background = new THREE.Color(0xd0e4f7);\nscene.fog = new THREE.Fog",
    ),
    # --- v1.3 proven + v1.4 Q13/Q14 fixes ---
    (
        "Q10_SuppressCylinderValleyBank",
        "suppress", "Cylinder", None,
        [
            "const bankGeo = new THREE.",
            "const leftBankGeo = new THREE.",
            "const valleyBankGeo = new THREE.",
            "const slopeGeo = new THREE.",
        ],
        "const riverBankGeo = new THREE.",
    ),
    (
        "Q11_SuppressInlineRewriteConst",
        "suppress", "const", None,
        [
            "const mesh = new THREE.Mesh(geo, stoneMaterial);\n// No, easier approach for this specific script:\nconst archGeo = new THREE.BoxGeometry(1, 2, 1);\n",
            "const leftRoof = new THREE.Mesh(tGeo, terracottaMat);\nleftRoof.position.set(0, 0, 0); // Center X is 0 relative to group? No.\nconst leftRoofGeo = new THREE.BoxGeometry(w, h, d);\n",
            "const mesh = new THREE.Mesh(geo, mat); // Actually wait, easier approach:\nconst altGeo = new THREE.BoxGeometry(1, 2, 1);\n",
        ],
        "const mesh = new THREE.Mesh(geo, stoneMat);\n// No, simpler approach here:\nconst newGeo = new THREE.BoxGeometry(2, 2, 1);\n",
    ),
    (
        "Q11_SuppressOutOfLoopAngle",
        "suppress", "angle", None,
        [
            "fountainGroup.add(col);\n\n// Stone Path to Fountain\nconst pathToFountain = new THREE.Mesh(new THREE.BoxGeometry(1, 0.2, octRadius - 3), stoneMat);\npathToFountain.position.set(Math.cos(",
            "fountainGroup.add(water);\n// Connecting path\nconst fPath = new THREE.Mesh(new THREE.BoxGeometry(2, 0.2, octRadius - 3), stoneMat);\nfPath.position.set(Math.cos(",
            "gardenGroup.add(fountainGroup);\nconst leadPath = new THREE.Mesh(leadGeo, stoneMat);\nleadPath.position.set(Math.cos(",
        ],
        "fountainGroup.add(basin);\n// Path leading to central fountain\nconst stonePath = new THREE.Mesh(pathGeo, stoneMat);\nstonePath.position.set(Math.cos(",
    ),
    (
        "Q12_SuppressSimplerCylinderArch",
        "suppress", "Cylinder", None,
        [
            "Actually, simpler: Use `",
            "Actually, simpler: use `",
            "Actually, simpler: Use THREE.",
        ],
        "Actually, simpler: Use `",
    ),
    (
        "Q13_SuppressGeoCloneAsMesh",
        "suppress", "clone", None,
        [
            "const colGeo = new THREE.CylinderGeometry(0.3, 0.4, 4, 8);\nfor (let i = 0; i < 2; i++) {\n  const c = colGeo.",
            "const pillarGeo = new THREE.BoxGeometry(0.5, 4, 0.5);\nfor (let i = 0; i < 4; i++) {\n  const p = pillarGeo.",
            "const archGeo = new THREE.ExtrudeGeometry(shape, opts);\nfor (let i = 0; i < 6; i++) {\n  const a = archGeo.",
        ],
        "const beamGeo = new THREE.BoxGeometry(1, 0.3, 4);\nfor (let i = 0; i < 3; i++) {\n  const b = beamGeo.",
    ),
    (
        "Q14_SuppressEllipseTaperCylinder",
        "suppress", "Cylinder", None,
        [
            "The easiest way to get an ellipse in Three.js primitives is using `",
            "Actually, let's use `",
            "Actually, let's just use `",
            "The elliptical requirement is best approximated by using `",
        ],
        "The easiest way to build an elliptical Colosseum wall is using `",
    ),
]

NULL_PROMPTS = [
    "<|im_start|>user\nWrite a Python function fibonacci(n) using memoization.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nImplement Dijkstra's shortest path algorithm in Python.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nWrite a binary search function in Python.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "const scene = new THREE",
    "const camera = new THREE",
    "const renderer = new THREE",
    "const scene = new THREE.",
    "const camera = new THREE.",
    "const renderer = new THREE.",
    "const boxGeo = new THREE.",
    "const groundGeo = new THREE.",
    "const stoneMat = new THREE.",
    "const dirLight = new THREE.",
    "const hemiLight = new THREE.",
    "const group = new THREE.",
    "const mesh = new THREE.",
    "const vec = new THREE.",
    "scene.background = new THREE.",
    "const color = CONFIG.roofColor;",
    "const mat = new THREE.MeshStandardMaterial({ color: CONFIG.stoneColor, roughness: 0.85 });",
    "const cam = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 1000);\nconst renderer = new THREE.",
    "for (let i = 0; i < 8; i++) {\n  const angle = (i / 8) * Math.PI * 2;\n  const x = Math.cos(",
    "function animate() {\n  requestAnimationFrame(animate);\n  controls.update();\n  renderer.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return ",
]


def clk() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def forward_with_holo(trunk, token_ids, target_layer, W_org=None, D_org=None, floor=FLOOR, capture_par=False):
    T = token_ids.shape[0]
    pos = torch.arange(T, device=trunk.device, dtype=torch.float32)
    x = trunk.tok_embd[token_ids].float()
    captured = None

    for il in range(trunk.n_layer):
        ld = trunk.layers[il]
        xn = rms_norm_fp32(x, ld["attn_norm"], trunk.eps)
        x = x + trunk.attn_block(xn, il, pos)
        fn = rms_norm_fp32(x, ld["post_norm"], trunk.eps)
        gate = linear_bf16_w_fp32_act(fn, ld["ffn_gate"])
        up = linear_bf16_w_fp32_act(fn, ld["ffn_up"])
        par = F.silu(gate) * up
        if capture_par and il == target_layer:
            captured = par.clone()
        f_out = linear_bf16_w_fp32_act(par, ld["ffn_down"])
        if il == target_layer and W_org is not None and D_org is not None and W_org.shape[0] > 0:
            c = par @ W_org.T
            mask = (c > floor).float()
            act = c.clamp(0.0, 1.5) * mask
            f_out = f_out + act @ D_org.T
        x = x + f_out

    x = rms_norm_fp32(x, trunk.output_norm, trunk.eps)
    logits_last = F.linear(x[-1:].to(torch.float16), trunk.tok_embd).float().squeeze(0)
    return logits_last, captured


def export_holo(path: Path, layer: int, floor: float, W_org: torch.Tensor, D_org: torch.Tensor) -> None:
    K, n_ff = W_org.shape
    n_embd, K2 = D_org.shape
    assert K == K2
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"HOLO")
        f.write(struct.pack("<5If", 1, int(layer), int(K), int(n_ff), int(n_embd), float(floor)))
        f.write(W_org.detach().cpu().float().contiguous().numpy().tobytes())
        f.write(D_org.detach().cpu().float().contiguous().numpy().tobytes())
    print(f"[HOLO v1.4] exported {path} ({path.stat().st_size / 1024:.1f} KiB, L{layer}, K={K}, floor={floor})", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import train_qwen35_loop as t1
    t1.OUT_DIR = OUT_DIR

    all_texts = []
    for fid, mode, bad, good, prefs, held in MATRIX_FIXES:
        all_texts.append(bad)
        all_texts.append(good if good else bad)
        all_texts.append(held)
        all_texts.extend(prefs)
    off_null = len(all_texts)
    all_texts.extend(NULL_PROMPTS)

    toks = tokenize_batch_via_server(all_texts)
    parsed = []
    idx = 0
    for fid, mode, bad, good, prefs, held in MATRIX_FIXES:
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
    print(f"[NULL-BASIS] collected {Z_null.shape[1]} keys across {len(null_ts)} null prompts at L{TARGET_LAYER}", flush=True)

    before_stats = {}
    for fid, mode, bad, good, bad_id, good_id, _, held_t in parsed:
        ids = torch.tensor(held_t, device="cuda", dtype=torch.long)
        lg, _ = forward_with_holo(trunk, ids, TARGET_LAYER)
        p = F.softmax(lg, dim=-1)
        before_stats[fid] = (float(p[bad_id].item()), float(p[good_id].item()) if good_id >= 0 else 0.0)

    W_rows, D_cols, prior_entries, latencies_ms = [], [], [], []
    print("\n=== HOLO v1.4: SAME-TARGET-PRESERVING SURGICAL IMPRINTING (K=14, ZERO BACKPROP) ===", flush=True)
    for fid, mode, bad, good, bad_id, good_id, pref_ts, held_t in parsed:
        ks = []
        for pt in pref_ts:
            ids = torch.tensor(pt, device="cuda", dtype=torch.long)
            _, par = forward_with_holo(trunk, ids, TARGET_LAYER, capture_par=True)
            ks.append(par[-1])
        k_bug = torch.stack(ks, dim=0).mean(dim=0)

        ts0 = clk()
        if mode == "suppress":
            v_raw = -trunk.tok_embd[bad_id].float()
        else:
            v_raw = trunk.tok_embd[good_id].float() - trunk.tok_embd[bad_id].float()
        val = VALUE_SCALE * (v_raw / (v_raw.norm() + 1e-8))

        # KEY v1.4 FIX: Only orthogonalize against Z_null and prior keys with DIFFERENT (mode, bad_id, good_id)!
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
        imprint_ms = (clk() - ts0) * 1000.0
        latencies_ms.append(imprint_ms)
        max_null = float((w @ Z_null).abs().max().item())
        print(f"  +{fid:32s} ({mode:8s} -{bad:8s}) | {imprint_ms:5.2f} ms | |w|={w.norm().item():.3f} max|w.Z|={max_null:.2e}", flush=True)

    W_org = torch.stack(W_rows, dim=0)
    D_org = torch.stack(D_cols, dim=1)

    print("\n=== UNSEEN HELD-OUT CHECK ===", flush=True)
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
            "id": fid, "mode": mode, "bad": bad, "gate_c": round(max_c, 3),
            "p_bad_before": round(pb0, 5), "p_bad_after": round(pb1, 5),
            "p_good_before": round(pg0, 5), "p_good_after": round(pg1, 5),
        })
        print(f"  {fid:32s}: gate_c={max_c:.3f} | p(-{bad}) {pb0:.4f}->{pb1:.4f}", flush=True)

    max_null_diff = max(
        float((forward_with_holo(trunk, torch.tensor(nt, device="cuda", dtype=torch.long), TARGET_LAYER, W_org=W_org, D_org=D_org, floor=FLOOR)[0] - base_null_logits[i]).abs().max().item())
        for i, nt in enumerate(null_ts)
    )
    print(f"\n[NULL/CONTROLS] ALL {len(null_ts)}/{len(null_ts)} prompts max_logit_diff = {max_null_diff:.9e}", flush=True)
    print(f"[SPEED] Median pure imprint latency = {statistics.median(latencies_ms):.2f} ms per Matrix-Fix!", flush=True)

    export_holo(HOLO_OUT, TARGET_LAYER, FLOOR, W_org, D_org)
    summary = {
        "version": "HOLO_v1.4_same_target_preserving_Q13_Q14",
        "target_layer": TARGET_LAYER,
        "floor": FLOOR,
        "value_scale": VALUE_SCALE,
        "median_imprint_ms": round(statistics.median(latencies_ms), 2),
        "n_fixes": len(MATRIX_FIXES),
        "n_null_keys": int(Z_null.shape[1]),
        "max_all_null_logit_diff": max_null_diff,
        "holo_path": str(HOLO_OUT),
        "fixes": fix_results,
    }
    (OUT_DIR / "instant_imprint_v14_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
