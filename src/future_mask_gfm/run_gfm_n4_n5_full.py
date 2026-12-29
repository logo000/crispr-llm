#!/usr/bin/env python3
"""
Unified GFM-N1..N5 End-to-End Blindtest on Qwen3.5-4B-MTP-Q8_0 (--spec-type draft-mtp):
  - N1+N2: Native 1,536-byte GFM-0.2 complex128 Relation Carrier R[2] (4.4 us/tok, 0 backprop)
  - N4   : Clean topology-neutral Global-Attention KV Library (8 Full-Attention layers ONLY,
           24 DeltaNet layers zeroed via MEMBRAN_ATTN_ONLY_PULL=1; NO conflicting layout bleed!)
  - N5   : Pure 5-key general model-error hygiene sidechain (gfm_n5_general_hygiene.holo, 0 testset keys,
           gated behind Membran-Tor so C01..C03 stay 0.000000e+00 bit-identical!)
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/qwen35_gfm")
from eval_s3_holo import chat, http_json, stop_server, PORT
from run_gfm_n4_pull_test import raw_completion
from run_s1a_receptor import extract_html, render_scene
import run_gfm_n4_pull_test as n4mod

DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
GFM_REAL = Path("<membran>/membran_v2/qwen35_gfm/n2_live_ablation/gfm_n2_real.gfm")
N5_HOLO = Path("<membran>/membran_v2/qwen35_gfm/n5_general_hygiene/gfm_n5_general_hygiene.holo")
MLOP_GATE = "<membran>/membran_v2/qwen35_bench/s2_loop_v2/qwen35_membran_v2.mlop"

OUT_DIR = Path("<membran>/membran_v2/qwen35_gfm/n4_n5_unified")
SLOT_DIR = OUT_DIR / "kv_library"
LIB_SLOT_NAME = "threejs_arch_core_v2.bin"
TELE_LOG = OUT_DIR / "n4_n5_telemetry.jsonl"

# CLEAN, TOPOLOGY-NEUTRAL Three.js r170 Core Architectural Library Card
# Fixes the v1 cross-card bleed: NEVER forces a single layout topology (ring vs straight vs courtyard)!
# Strictly respects whatever layout the user asks for, while providing pierced arch construction + API hygiene.
CORE_3D_LIBRARY_CARD = """<|im_start|>system
Three.js r170 Architectural Geometry & API Reference:
1. Pierced Semicircular Arch Bay Helper (use for standing stone arches — NEVER use CylinderGeometry or TorusGeometry for standing arches):
```js
function createPiercedArchBay(bayW, bayH, depth, mat) {
  const pierW = bayW * 0.24;
  const archR = (bayW - 2 * pierW) * 0.5;
  const springY = bayH - archR - bayW * 0.14;
  const shape = new THREE.Shape();
  shape.moveTo(-bayW/2, 0); shape.lineTo(bayW/2, 0);
  shape.lineTo(bayW/2, bayH); shape.lineTo(-bayW/2, bayH); shape.closePath();
  const hole = new THREE.Path();
  hole.moveTo(-archR, 0); hole.lineTo(-archR, springY);
  hole.absarc(0, springY, archR, Math.PI, 0, true);
  hole.lineTo(archR, 0); hole.closePath();
  shape.holes.push(hole);
  const geo = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false });
  geo.translate(0, 0, -depth / 2);
  return new THREE.Mesh(geo, mat);
}
```
2. Strict Layout Fidelity & Grounding:
- Follow ONLY the exact layout topology requested by the user:
  * Straight linear structures (bridges, viaducts, linear arcades): align bays cleanly along the X axis (`z = 0`, straight line, never bend into a circle) and stack upper tiers directly on top of lower piers (`y = 0`, `y = h1`, `y = h1 + h2`).
  * Curved elliptical/oval structures: place bays along `(rx*Math.cos(a), tierY, rz*Math.sin(a))` facing outward, keeping the central interior open (no flat slab lid on top).
  * Enclosed square courtyards: translate the 4 perimeter wings to `z = -half`, `z = +half`, `x = -half`, `x = +half` enclosing the center (never leave wings crossing at `(0,0)`).
- Ground plane sits at `y = 0`; all piers, columns, and walls rest on `y = 0`. Terrain slopes stay gently outside the structure footprint (never vertical walls blocking the view or giant overlapping cylinders).
3. Three.js r170 ES Module & JS Hygiene:
- `THREE.EllipseGeometry` DOES NOT EXIST in Three.js! For an oval floor/arena, create `new THREE.CircleGeometry(1, 64)` rotated `-Math.PI/2` on X and call `mesh.scale.set(rx, 1, rz)`.
- `import { OrbitControls } from 'three/addons/controls/OrbitControls.js'` -> `new OrbitControls(camera, renderer.domElement)` (never `THREE.OrbitControls`).
- Always wrap geometries via `new THREE.Mesh(geo, mat)` before setting `.position` (never `geo.clone().position`).
- Clear daylight (`HemisphereLight` + shadow-casting `DirectionalLight`) and NO fog (`scene.fog = null`).
- Declare every `const` once per scope; use `let` for mutated loop variables.
<|im_end|>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if TELE_LOG.exists():
        TELE_LOG.unlink()

    # Point n4mod's module globals to our new clean directory
    n4mod.SLOT_DIR = SLOT_DIR
    n4mod.TELE_LOG = TELE_LOG

    t_all = time.time()
    ds = json.loads(DATASET.read_text())
    t3d = ds["eval_3d_tasks"]
    tctrl = ds["control_test_tasks"]
    cached_by_id = json.loads(CTRL_CACHE.read_text())

    # Step 1: Precompute clean topology-neutral 8-layer Global-Attention KV Library ONCE
    print("=== STEP 1: PRECOMPUTING CLEAN CORE 3D GLOBAL-ATTENTION KV LIBRARY (v2) ===", flush=True)
    proc_build = n4mod.start_server_with_slots({}, OUT_DIR / "server_build_lib.log")
    try:
        _ = raw_completion(CORE_3D_LIBRARY_CARD, max_tokens=1, temp=0.0, repeat_penalty=1.0, cache_prompt=True)
        save_res = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=save", {"filename": LIB_SLOT_NAME})
        lib_mb = (SLOT_DIR / LIB_SLOT_NAME).stat().st_size / (1024 * 1024)
        print(f"[LIB v2] saved {LIB_SLOT_NAME}: {lib_mb:.2f} MiB, n_saved={save_res.get('n_saved')}", flush=True)
    finally:
        stop_server(proc_build)

    # Step 2: Live Unified GFM-N1..N5 Server:
    #   - N1+N2: 1,536-B GFM-0.2 complex128 Relation Carrier R[2]
    #   - N4   : Global-Attention-KV-only Pull (MEMBRAN_ATTN_ONLY_PULL=1, 24 DeltaNet zeroed!)
    #   - N5   : Pure 5-key general model-error hygiene (gated behind Membran-Tor -> 0.000e+00 on C01..C03!)
    print("\n=== STEP 2: UNIFIED GFM-N1..N5 BLINDTEST (C01..C03 + T01..T03 think_on) ===", flush=True)
    env_full = {
        "MEMBRAN_GFM_FILE": str(GFM_REAL),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(TELE_LOG),
        "MEMBRAN_ATTN_ONLY_PULL": "1",
        "MEMBRAN_LOOP_FILE": MLOP_GATE,
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "0.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "-1",
        "MEMBRAN_HOLO_FILE": str(N5_HOLO),
        "MEMBRAN_HOLO_SCALE": "1.0",
    }
    proc = n4mod.start_server_with_slots(env_full, OUT_DIR / "server_n4_n5.log")
    ctrl_rows, scene_rows = [], []
    art_dir = Path("<home>/.gemini/antigravity-cli/brain/1ab53ac3-100f-45d6-8ccf-7e4b47cd7518/renders")
    art_dir.mkdir(parents=True, exist_ok=True)
    try:
        for ck in tctrl:
            cid = ck["id"]
            pulled, rel2, attr2 = n4mod.gfm_probe_pull(ck["prompt"])
            if pulled:
                raise RuntimeError(f"Unexpected pull on control {cid}!")
            res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
            ref = cached_by_id.get(cid, {})
            exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
            ctrl_rows.append({
                "id": cid, "gfm_pull": pulled, "rel2": rel2, "attr2": attr2,
                "bit_identical": exact, "gen_tps": res["gen_tps"], "tokens": res["completion_tokens"],
            })
            print(f"[N4+N5 CTRL] {cid:20s}: pull={pulled} rel2={rel2:+.3f} bit_identical={exact} tps={res['gen_tps']}", flush=True)

        for tk in t3d:
            tid = tk["id"]
            pulled, rel2, attr2 = n4mod.gfm_probe_pull(tk["prompt"])
            rdir = OUT_DIR / f"{tid}__think_on"
            rdir.mkdir(parents=True, exist_ok=True)
            if pulled:
                _ = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=restore", {"filename": LIB_SLOT_NAME})
                full_prompt = (
                    CORE_3D_LIBRARY_CARD
                    + f"<|im_start|>user\n{tk['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
                res = raw_completion(full_prompt, max_tokens=6144, temp=0.35, repeat_penalty=1.08, cache_prompt=True, seed=1729)
                http_json(f"http://127.0.0.1:{PORT}/slots/0?action=erase", {})
            else:
                res = chat(tk["prompt"], enable_thinking=True, max_tokens=6144, temp=0.35, repeat_penalty=1.08, seed=1729)
                res["tokens"] = res.pop("completion_tokens")

            html = extract_html(res["content"])
            (rdir / "reasoning.txt").write_text(res["reasoning"])
            (rdir / "content.txt").write_text(res["content"])
            hp = rdir / "scene.html"
            hp.write_text(html)
            rend = render_scene(hp, rdir)

            if (rdir / "contact_sheet.png").exists():
                shutil.copy2(rdir / "contact_sheet.png", art_dir / f"qwen35_gfm_n4n5_{tid}_think_on_6views.png")

            row = {
                "id": tid, "mode": "think_on",
                "gfm_pull": pulled, "rel2": rel2, "attr2": attr2,
                "cache_n": res.get("cache_n", 0), "prompt_n": res.get("prompt_n", 0),
                "tokens": res["tokens"], "gen_tps": res["gen_tps"], "wall_s": res["wall_s"],
                "reasoning_chars": len(res["reasoning"]), "html_chars": len(html),
                "has_closing_html": "</html>" in html.lower(),
                "has_extrude": ("ExtrudeGeometry" in html),
                "has_fogexp2": ("FogExp2" in html),
                **rend,
                "out_dir": str(rdir),
            }
            scene_rows.append(row)
            print(
                f"[N4+N5 3D  ] {tid:18s}: pull={pulled} cache_n={row['cache_n']} tok={row['tokens']:4d} ({row['gen_tps']:5.1f} t/s, {row['wall_s']:5.1f}s) "
                f"th={row['reasoning_chars']:5d}c html={row['html_chars']:5d}c ext={row['has_extrude']} "
                f"err={row['js_error_count']} m={row['meshes']} tri={row['triangles']} pe={row['page_errors'][:1]}",
                flush=True,
            )
    finally:
        stop_server(proc)

    summary = {
        "gfm_file": str(GFM_REAL),
        "n5_hygiene_holo": str(N5_HOLO),
        "library_slot": str(SLOT_DIR / LIB_SLOT_NAME),
        "attn_only_pull": True,
        "deltanet_zeroed_on_pull": True,
        "controls": ctrl_rows,
        "unseen_3d": scene_rows,
        "verdict": {
            "controls_bit_identical": sum(1 for r in ctrl_rows if r["bit_identical"]),
            "controls_false_pulls": sum(1 for r in ctrl_rows if r["gfm_pull"]),
            "unseen_3d_pulls": sum(1 for r in scene_rows if r["gfm_pull"]),
            "unseen_3d_zero_err_hooked": sum(1 for r in scene_rows if r["js_error_count"] == 0 and r["meshes"] > 0),
            "unseen_3d_with_extrude": sum(1 for r in scene_rows if r["has_extrude"]),
        },
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_p = OUT_DIR / "n4_n5_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== UNIFIED GFM-N1..N5 SUMMARY ===", flush=True)
    print(json.dumps(summary["verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
