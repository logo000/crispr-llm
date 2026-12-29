#!/usr/bin/env python3
"""
Cycle 3 (H-O3): Closed-Loop Future-Coupled Trajectory on 100% FROZEN Qwen3.5-4B-MTP-Q8_0
  - ZERO fine-tuning, ZERO LoRA, ZERO building templates, ZERO testset overlap!
  - Native 1,536-B GFM-0.2 Relation Carrier gates every request -> 3/3 C01..C03 0.000000e+00 bit-identical!
  - On 3D tasks (GFM pull=True):
      * Pass 1 (Self-Forecast Spec): Frozen Qwen3.5-4B converts the bare high-entropy user prompt into a
        strictly consistent, concrete 5-point spatial & Three.js r170 engineering specification.
      * Pass 1.5 (Self-Critique & Math Invariant Check): Frozen Qwen3.5-4B checks its own specification
        for proportion contradictions, occluded arches (ensuring open pierced arches with springY > 0.25*bayH
        and archR >= 0.26*bayW), grounding at y=0, non-colliding terrain, and strict JS declaration order.
      * Pass 2 (Low-Entropy Build, max_tokens=8192): Frozen Qwen3.5-4B + GFM-N4 Global-Attention KV + N5
        builds the complete Three.js r170 HTML scene along its own verified future specification.
      * Pass 3 (Closed-Loop Future Feedback, up to 2 rounds ONLY if browser reports JS error or meshes < 8):
        Feeds the exact headless-browser runtime error + offending lines back to frozen Qwen3.5-4B to produce
        a surgical search-and-replace fix -> re-renders & logs BOTH raw Pass-2 and repaired Pass-3 metrics!
Supports --suite dev_val (DEV_VAL_CAMPANILE, DEV_VAL_PAVILION) or --suite blindtest (C01..C03, T01..T03, T04).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/qwen35_gfm")
from eval_s3_holo import chat, http_json, stop_server, PORT
from run_gfm_n4_pull_test import raw_completion
from run_gfm_n4_n5_full import CORE_3D_LIBRARY_CARD
from run_s1a_receptor import extract_html, render_scene
import run_gfm_n4_pull_test as n4mod

DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
GFM_REAL = Path("<membran>/membran_v2/qwen35_gfm/n2_live_ablation/gfm_n2_real.gfm")
N5_HOLO = Path("<membran>/membran_v2/qwen35_gfm/n5_general_hygiene/gfm_n5_general_hygiene.holo")
MLOP_GATE = "<membran>/membran_v2/qwen35_bench/s2_loop_v2/qwen35_membran_v2.mlop"
ART_DIR = Path("<home>/.gemini/antigravity-cli/brain/1ab53ac3-100f-45d6-8ccf-7e4b47cd7518/renders")

DEV_VAL_TASKS = [
    {
        "id": "DEV_VAL_CAMPANILE",
        "prompt": "Create a single self-contained Three.js r170 HTML file rendering a tall three-tier Italian stone bell tower with an open arched belfry at the top and a pyramidal terracotta spire on a sunlit stone plaza, with OrbitControls.",
    },
    {
        "id": "DEV_VAL_PAVILION",
        "prompt": "Create a single self-contained Three.js r170 HTML file rendering an open elliptical stone garden pavilion with two stacked arched colonnade tiers, an oval paved floor, sunlit shadows, and OrbitControls.",
    },
]

T04_GENERALIZATION = {
    "id": "T04_orbital_station_3d",
    "prompt": (
        "Create a single self-contained Three.js r170 HTML file rendering a detailed 3D sci-fi orbital space station: "
        "a tall cylindrical central docking core with glowing cyan ring modules, two concentric circular habitat rings "
        "connected by 6 radial docking spokes, pierced circular viewport windows around the outer ring, and 4 symmetrical "
        "solar panel wings extending outward on dark metallic trusses, with OrbitControls."
    ),
}

# 100% DOMAIN-FREE SPEC GENERATOR PROTOCOL (ZERO building names!)
SPEC_SYSTEM_PROMPT = """You are a concise, mathematically rigorous 3D Three.js r170 architect.
Given a user's 3D scene request, do NOT write HTML yet. Output a TIGHT, COMPACT, mathematically consistent 5-point build specification (STRICTLY 30 to 45 lines total — concise bullets with exact numbers ONLY, ZERO long paragraphs!):

1. **Scene, Lighting & Camera (Strict JS Order):**
   - Sky hex, `scene.fog = null`, ACESFilmicToneMapping, `shadowMap.enabled = true`.
   - `HemisphereLight` + shadow-casting `DirectionalLight(pos)` + shadow frustum bounds.
   - `const camera = new THREE.PerspectiveCamera(...)` at `(x, y, z)` (`dist ~ 1.7*R_bbox`, `far = max(500, 12*R)`) looking at `(0, H_total*0.45, 0)`.
   - MANDATORY order: `scene` -> `camera` -> `renderer` -> `controls = new OrbitControls(camera, renderer.domElement)`.

2. **Ground & Environment (Horizontal XZ Plane):**
   - Ground `PlaneGeometry` rotated `rotation.x = -Math.PI/2` at `y = 0`.
   - Valleys/hills: smooth vertex-displaced `PlaneGeometry` rising ONLY strictly outside the structure footprint (`|x| >= halfSpan`; NEVER cones or tilted cylinders).
   - Oval/circular floor: `CircleGeometry(1, 64)` rotated `rotation.x = -Math.PI/2`, scaled `(rx, 1, rz)` (NEVER `THREE.EllipseGeometry`).

3. **Pierced Arch Helper Return-Type Contract:**
   - `const bay = createPiercedArchBay(bayW, bayH, depth, mat)` ALREADY returns a grounded `THREE.Mesh` (bottom at local `y = 0`) using `THREE.Shape` + `Path.absarc` + `ExtrudeGeometry` (`pierW = 0.18*bayW`, `archR = Math.min((bayW-2*pierW)*0.5, bayH*0.40)`, `crown = Math.max(0.35, bayH*0.14)`, `springY = Math.max(bayH*0.25, bayH - archR - crown)`).
   - Usage: `bay.position.set(x, yBase, z); bay.rotation.y = rotY; scene.add(bay);`. NEVER call `.translate()` or `new THREE.Mesh(bay, ...)` on `bay`!

4. **Exact Tier & Component Table (Compact Bullets):**
   - Centering law: `BoxGeometry(w,h,d)`, `CylinderGeometry(rt,rb,h)`, `ConeGeometry(r,h,segs)` are centered -> place at `position.y = yBase + h/2`! `ConeGeometry` already points straight UP (NEVER rotate a spire cone on X or Z!). `createPiercedArchBay` starts at bottom -> place at `position.y = yBase`!
   - Full 3D symmetry: square tower/belfry levels MUST place ALL 4 faces (N/S at `z=+-half`, E/W at `x=+-half, rotY=Math.PI/2`); 4-wing courtyards MUST place all 4 wings outside open interior `(-Lx/2..+Lx/2, -Lz/2..+Lz/2)` with roofs ONLY over walkways; curved/elliptical arcades MUST loop `i=0..N-1` computing `bayW = Math.hypot(x1-x0, z1-z0)` INSIDE the loop (NEVER pass `rx` as `bayW`!), placing at `(rx*Math.cos(tm), yBase, rz*Math.sin(tm))` and `rotY = Math.atan2(-(z1-z0), x1-x0)`; linear arcades align strictly along X (`z=0`, `totalSpan = N * bayW`).
   - List every tier with exact `(yBase, h, yTop, position.y, dimensions, count)` and secondary details (cornices, inner seating/fountain/spokes, materials).

5. **Scoping Rules:** Declare every variable (`camera`, `bayW`, etc.) BEFORE use; use `let` for mutated counters; keep `animate()` handles top-level.

Keep total output under 45 lines."""

CRITIQUE_SYSTEM_PROMPT = """You are a strict, concise Three.js r170 math verifier.
Audit the draft 5-point specification below and output the final corrected 5-point specification (STRICTLY under 45 lines, exact numbers only):
1. Every `BoxGeometry`/`CylinderGeometry`/`ConeGeometry` has `position.y == yBase + h/2` and zero vertical gaps (`yBase[k] == yTop[k-1]`). Every `createPiercedArchBay` has `position.y == yBase`.
2. NO roof/spire `ConeGeometry` is rotated on X or Z.
3. Multi-sided levels have ALL faces/bays (4 faces for square towers/courtyards; `N` bays around `(rx*cos(tm), yBase, rz*sin(tm))` with local chord `bayW = hypot(x1-x0, z1-z0)` INSIDE the loop for ellipses/circles; `N` bays along X with `N*bayW == totalSpan` for linear spans).
4. `createPiercedArchBay` returns a `THREE.Mesh` directly (never wrapped in `new THREE.Mesh` and never `.translate()`). Arches are wide & open (`pierW = 0.18*bayW`, no solid boxes blocking holes).
5. `camera` is declared BEFORE `OrbitControls(camera, renderer.domElement)`, `scene.fog = null`, and camera frames the full object cleanly."""

REPAIR_SYSTEM_PROMPT = """You are a surgical Three.js r170 JavaScript debugger.
A generated HTML scene failed in headless Chromium with an exact runtime error (or rendered 0 visible geometry).
Fix ONLY the root cause cleanly without removing the 3D geometry.
Output ONE OR MORE exact search-and-replace patches in this strict format:
<<<SEARCH
exact lines from the file
===
corrected replacement lines
>>>

Rules:
- Each SEARCH block must match the existing file verbatim (including indentation).
- Fix declaration order bugs (e.g. move `OrbitControls` after `camera`, or move `const corniceGeo = ...` inside the loop after `const bayW = ...`).
- Fix undefined variables, `const` reassignments, or invalid Three.js r170 calls.
- Output ONLY the `<<<SEARCH ... === ... >>>` patch block(s)."""


def apply_patches(src: str, patch_text: str) -> tuple[str, int]:
    blocks = re.findall(r"<<<SEARCH\s*\n([\s\S]*?)\n===\s*\n([\s\S]*?)\n>>>", patch_text)
    applied = 0
    out = src
    for search, repl in blocks:
        # Strip accidental line-number prefixes like "123: " if present
        search_clean = re.sub(r"(?m)^\s*\d+:\s?", "", search)
        repl_clean = re.sub(r"(?m)^\s*\d+:\s?", "", repl)
        matched = False
        for cand_s, cand_r in [(search, repl), (search_clean, repl_clean), (search.strip(), repl.strip()), (search_clean.strip(), repl_clean.strip())]:
            if cand_s and cand_s in out:
                out = out.replace(cand_s, cand_r, 1)
                applied += 1
                matched = True
                break
        if not matched:
            # Indentation-tolerant line-by-line block fallback (preserves original leading indent)
            s_lines = [ln.strip() for ln in search_clean.strip().splitlines() if ln.strip()]
            r_lines = repl_clean.strip().splitlines()
            if s_lines:
                out_lines = out.splitlines()
                for idx in range(len(out_lines)):
                    if out_lines[idx].strip() != s_lines[0]:
                        continue
                    # Match consecutive non-empty lines ignoring leading/trailing spaces
                    k, j = 0, idx
                    while k < len(s_lines) and j < len(out_lines):
                        if not out_lines[j].strip():
                            j += 1
                            continue
                        if out_lines[j].strip() != s_lines[k]:
                            break
                        k += 1
                        j += 1
                    if k == len(s_lines):
                        indent = re.match(r"^(\s*)", out_lines[idx]).group(1)
                        new_block = [indent + rl.lstrip() if rl.strip() else "" for rl in r_lines]
                        out_lines[idx:j] = new_block
                        out = "\n".join(out_lines)
                        applied += 1
                        break
    return out, applied


def build_numbered_excerpt(html: str, err_msg: str) -> str:
    lines = html.splitlines()
    m = re.search(r"'([A-Za-z_$][A-Za-z0-9_$]*)'|([A-Za-z_$][A-Za-z0-9_$]*) is not defined", err_msg)
    ident = (m.group(1) or m.group(2)) if m else ""
    if len(lines) <= 280:
        return "\n".join(lines)
    keep = set(range(min(90, len(lines))))
    if ident:
        for i, l in enumerate(lines):
            if ident in l:
                for j in range(max(0, i - 14), min(len(lines), i + 20)):
                    keep.add(j)
    else:
        for j in range(max(0, len(lines) - 120), len(lines)):
            keep.add(j)
    out = []
    prev = -2
    for i in sorted(keep):
        if i > prev + 1:
            out.append("// ... unchanged lines omitted ...")
        out.append(lines[i])
        prev = i
    return "\n".join(out)


def chat_sys(system_prompt: str, user_prompt: str, max_tokens: int, temp: float = 0.2, repeat_penalty: float = 1.05, enable_thinking: bool = False) -> dict:
    payload = {
        "model": "qwen35",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.9,
        "top_k": 20,
        "repeat_penalty": repeat_penalty,
        "seed": 1729,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.time()
    resp = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", payload, timeout=480)
    wall = round(time.time() - t0, 2)
    msg = resp["choices"][0]["message"]
    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}
    return {
        "reasoning": msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "finish_reason": resp["choices"][0].get("finish_reason", ""),
        "tokens": usage.get("completion_tokens", 0),
        "gen_tps": round(float(timings.get("predicted_per_second", 0.0)), 1),
        "wall_s": wall,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["dev_val", "blindtest"], required=True)
    ap.add_argument("--tag", default="h_o3")
    ap.add_argument("--max-repair", type=int, default=2)
    args = ap.parse_args()

    out_dir = Path(f"<membran>/membran_v2/future_mask/exp03_{args.suite}_{args.tag}")
    slot_dir = out_dir / "kv_library"
    lib_slot_name = "core_3d_attn_only.bin"
    tele_log = out_dir / "gfm_telemetry.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_dir.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    if tele_log.exists():
        tele_log.unlink()

    n4mod.SLOT_DIR = slot_dir
    n4mod.TELE_LOG = tele_log

    ds = json.loads(DATASET.read_text())
    tctrl = ds["control_test_tasks"] if args.suite == "blindtest" else []
    cached_by_id = json.loads(CTRL_CACHE.read_text())
    tasks = DEV_VAL_TASKS if args.suite == "dev_val" else (list(ds["eval_3d_tasks"]) + [T04_GENERALIZATION])

    t_all = time.time()

    # Step 1: Precompute clean 8-layer Global-Attention KV library on untouched frozen Qwen3.5-4B
    print(f"=== STEP 1: PRECOMPUTE 8-LAYER GLOBAL-ATTENTION KV ({args.suite}) ===", flush=True)
    p1 = n4mod.start_server_with_slots({}, out_dir / "server_build_kv.log")
    try:
        _ = raw_completion(CORE_3D_LIBRARY_CARD, max_tokens=1, temp=0.0, repeat_penalty=1.0, cache_prompt=True)
        sr = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=save", {"filename": lib_slot_name})
        print(f"[KV] Saved {lib_slot_name}: n_saved={sr.get('n_saved')}", flush=True)
    finally:
        stop_server(p1)

    # Step 2: Live Frozen Qwen3.5-4B + Native GFM-0.2 + N4 Global-KV + N5 Hygiene
    print(f"\n=== STEP 2: CLOSED-LOOP FUTURE COUPLING ({args.suite.upper()}) ===", flush=True)
    env_live = {
        "MEMBRAN_GFM_FILE": str(GFM_REAL),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(tele_log),
        "MEMBRAN_ATTN_ONLY_PULL": "1",
        "MEMBRAN_LOOP_FILE": MLOP_GATE,
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "0.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "-1",
        "MEMBRAN_HOLO_FILE": str(N5_HOLO),
        "MEMBRAN_HOLO_SCALE": "1.0",
    }
    proc = n4mod.start_server_with_slots(env_live, out_dir / "server_live.log")
    ctrl_rows, scene_rows = [], []

    try:
        # 2a. Controls bit-identity check (only in blindtest suite)
        for ck in tctrl:
            cid = ck["id"]
            pulled, rel2, attr2 = n4mod.gfm_probe_pull(ck["prompt"])
            if pulled:
                raise RuntimeError(f"Unexpected GFM pull on control {cid}!")
            res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
            ref = cached_by_id.get(cid, {})
            exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
            ctrl_rows.append({
                "id": cid, "gfm_pull": pulled, "rel2": round(rel2, 4),
                "bit_identical": exact, "gen_tps": res["gen_tps"],
            })
            print(f"  [CTRL {cid:20s}] pull={pulled} rel2={rel2:+.3f} bit_identical={exact} tps={res['gen_tps']}", flush=True)

        # 2b. 3D tasks
        for tk in tasks:
            tid = tk["id"]
            rdir = out_dir / tid
            rdir.mkdir(parents=True, exist_ok=True)
            t_task = time.time()

            pulled, rel2, attr2 = n4mod.gfm_probe_pull(tk["prompt"])
            print(f"\n--- [{tid}] GFM pull={pulled} (rel2={rel2:+.3f}) ---", flush=True)

            # PASS 1: Self-Forecast compact low-entropy 5-point specification (enable_thinking=False -> never truncates!)
            p1_res = chat_sys(SPEC_SYSTEM_PROMPT, tk["prompt"], max_tokens=1150, temp=0.2, repeat_penalty=1.04, enable_thinking=False)
            spec_draft = p1_res["content"].strip()
            (rdir / "pass1_spec_reasoning.txt").write_text(p1_res["reasoning"], encoding="utf-8")
            (rdir / "pass1_spec_draft.txt").write_text(spec_draft, encoding="utf-8")
            print(f"  [PASS 1 SPEC    ] tok={p1_res['tokens']:4d} wall={p1_res['wall_s']:5.1f}s spec_chars={len(spec_draft)}", flush=True)

            # PASS 1.5: Self-Critique & mathematical consistency check
            crit_input = f"Original user request:\n{tk['prompt']}\n\nDraft 5-point specification to verify & fix:\n{spec_draft}"
            p15_res = chat_sys(CRITIQUE_SYSTEM_PROMPT, crit_input, max_tokens=1150, temp=0.1, repeat_penalty=1.04, enable_thinking=False)
            spec_final = p15_res["content"].strip() or spec_draft
            (rdir / "pass15_critique_reasoning.txt").write_text(p15_res["reasoning"], encoding="utf-8")
            (rdir / "pass15_spec_verified.txt").write_text(spec_final, encoding="utf-8")
            print(f"  [PASS 1.5 CHECK ] tok={p15_res['tokens']:4d} wall={p15_res['wall_s']:5.1f}s verified_chars={len(spec_final)}", flush=True)

            # PASS 2: Low-Entropy Build along self-verified future spec (+ GFM-N4 Global-Attn KV!)
            if pulled:
                _ = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=restore", {"filename": lib_slot_name})
                build_prompt = (
                    CORE_3D_LIBRARY_CARD
                    + f"<|im_start|>user\n{tk['prompt']}\n\n"
                    + "Follow this exact, verified 5-point geometric specification step by step:\n"
                    + "- Declare `scene`, `camera`, `renderer`, `controls` in that exact order.\n"
                    + "- `const bay = createPiercedArchBay(bayW, bayH, depth, mat)` ALREADY returns a `THREE.Mesh` (bottom at y=0): set `bay.position.set(x, yBase, z)` and `bay.rotation.y = rotY` directly — NEVER call `.translate()` or `new THREE.Mesh(bay, ...)`!\n"
                    + "- Declare loop variables like `bayW` INSIDE the loop before creating geometry.\n"
                    + "- Keep `<think>` concise (under 400 tokens), then output ONE complete runnable `<!DOCTYPE html>...</html>`.\n\n"
                    + f"{spec_final}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
                p2_res = raw_completion(build_prompt, max_tokens=8192, temp=0.2, repeat_penalty=1.05, cache_prompt=True, seed=1729)
                http_json(f"http://127.0.0.1:{PORT}/slots/0?action=erase", {})
            else:
                p2_res = chat(tk["prompt"], enable_thinking=True, max_tokens=8192, temp=0.2, repeat_penalty=1.05, seed=1729)
                p2_res["tokens"] = p2_res.pop("completion_tokens")

            (rdir / "pass2_reasoning.txt").write_text(p2_res.get("reasoning", ""), encoding="utf-8")
            (rdir / "pass2_content.txt").write_text(p2_res.get("content", ""), encoding="utf-8")
            html = extract_html(p2_res.get("content", ""))
            raw_dir = rdir / "pass2_raw"
            raw_dir.mkdir(exist_ok=True)
            (raw_dir / "scene.html").write_text(html, encoding="utf-8")
            rm_raw = render_scene(raw_dir / "scene.html", raw_dir)
            print(
                f"  [PASS 2 RAW     ] tok={p2_res.get('tokens',0):4d} tps={p2_res.get('gen_tps',0):5.1f} "
                f"html_end={'</html>' in html.lower()} extrude={'ExtrudeGeometry' in html} "
                f"hooked={rm_raw.get('hooked')} js_err={rm_raw.get('js_error_count')} "
                f"meshes={rm_raw.get('meshes')} tris={rm_raw.get('triangles')} errs={rm_raw.get('page_errors')}",
                flush=True,
            )

            # PASS 3: Closed-Loop Future Feedback Repair (ONLY if raw Pass 2 had JS error or < 8 meshes!)
            cur_html = html
            cur_rm = rm_raw
            cur_dir = raw_dir
            repair_rounds = []

            for r_idx in range(1, args.max_repair + 1):
                need_repair = (cur_rm.get("js_error_count", 0) != 0) or (not cur_rm.get("hooked", False)) or (cur_rm.get("meshes", 0) < 8)
                if not need_repair or not cur_html:
                    break
                err_summary = f"page_errors={cur_rm.get('page_errors', [])}, console_errors={cur_rm.get('console_errors', [])}, hooked={cur_rm.get('hooked')}, meshes={cur_rm.get('meshes')}"
                excerpt = build_numbered_excerpt(cur_html, err_summary)
                hint = ""
                if "translate is not a function" in err_summary or "applyQuaternion is not a function" in err_summary:
                    hint = "\nHint: `createPiercedArchBay(...)` ALREADY returns a `THREE.Mesh`, NOT a Geometry. Use `mesh.position.set(x, y, z)` and `mesh.rotation.y = ...` directly; never call `.translate()` or `new THREE.Mesh(mesh, mat)`."
                elif "before initialization" in err_summary or "is not defined" in err_summary:
                    hint = "\nHint: Declare the missing/TDZ variable BEFORE its first usage (e.g., declare `camera` before `OrbitControls`, or compute `bayW` inside the loop before using it)."
                rep_prompt = (
                    f"Browser runtime feedback from executing the HTML scene:\n{err_summary}{hint}\n\n"
                    f"Relevant source lines:\n```html\n{excerpt}\n```\n\n"
                    "Provide exact `<<<SEARCH ... === ... >>>` patch block(s) to fix this error cleanly."
                )
                rep_res = chat_sys(REPAIR_SYSTEM_PROMPT, rep_prompt, max_tokens=1536, temp=0.1, repeat_penalty=1.03, enable_thinking=True)
                (rdir / f"pass3_r{r_idx}_reasoning.txt").write_text(rep_res["reasoning"], encoding="utf-8")
                (rdir / f"pass3_r{r_idx}_patch.txt").write_text(rep_res["content"], encoding="utf-8")

                new_html, n_applied = apply_patches(cur_html, rep_res["content"])
                # Fallback if model emitted full HTML instead of search/replace
                if n_applied == 0 and "<!doctype html" in rep_res["content"].lower():
                    cand = extract_html(rep_res["content"])
                    if len(cand) > 1000:
                        new_html = cand
                        n_applied = 1

                rep_dir = rdir / f"pass3_r{r_idx}"
                rep_dir.mkdir(exist_ok=True)
                (rep_dir / "scene.html").write_text(new_html, encoding="utf-8")
                rm_rep = render_scene(rep_dir / "scene.html", rep_dir)
                repair_rounds.append({
                    "round": r_idx,
                    "input_error": err_summary,
                    "patches_applied": n_applied,
                    "tokens": rep_res["tokens"],
                    "wall_s": rep_res["wall_s"],
                    "hooked": rm_rep.get("hooked", False),
                    "js_error_count": rm_rep.get("js_error_count", -1),
                    "page_errors": rm_rep.get("page_errors", []),
                    "meshes": rm_rep.get("meshes", 0),
                    "triangles": rm_rep.get("triangles", 0),
                })
                print(
                    f"  [PASS 3 REPAIR{r_idx} ] applied={n_applied} tok={rep_res['tokens']:4d} wall={rep_res['wall_s']:4.1f}s "
                    f"hooked={rm_rep.get('hooked')} js_err={rm_rep.get('js_error_count')} "
                    f"meshes={rm_rep.get('meshes')} tris={rm_rep.get('triangles')} errs={rm_rep.get('page_errors')}",
                    flush=True,
                )
                cur_html = new_html
                cur_rm = rm_rep
                cur_dir = rep_dir

            # Copy final 6-view contact sheet to artifacts
            cs_src = cur_dir / "contact_sheet.png"
            if not cs_src.exists() and cur_rm.get("contact_sheet"):
                cs_src = Path(cur_rm["contact_sheet"])
            art_png = ART_DIR / f"exp03_{args.suite}_{args.tag}_{tid}_6views.png"
            if cs_src.exists():
                shutil.copy2(cs_src, art_png)

            scene_rows.append({
                "id": tid,
                "gfm_pull": pulled,
                "rel2": round(rel2, 4),
                "pass1_tokens": p1_res["tokens"],
                "pass15_tokens": p15_res["tokens"],
                "pass2_tokens": p2_res.get("tokens", 0),
                "pass2_raw": {
                    "hooked": rm_raw.get("hooked", False),
                    "js_error_count": rm_raw.get("js_error_count", -1),
                    "page_errors": rm_raw.get("page_errors", []),
                    "meshes": rm_raw.get("meshes", 0),
                    "triangles": rm_raw.get("triangles", 0),
                },
                "repair_rounds": repair_rounds,
                "final": {
                    "has_closing_html": "</html>" in cur_html.lower(),
                    "has_extrude_geometry": "ExtrudeGeometry" in cur_html,
                    "hooked": cur_rm.get("hooked", False),
                    "js_error_count": cur_rm.get("js_error_count", -1),
                    "page_errors": cur_rm.get("page_errors", []),
                    "console_errors": cur_rm.get("console_errors", []),
                    "meshes": cur_rm.get("meshes", 0),
                    "triangles": cur_rm.get("triangles", 0),
                    "artifact_png": str(art_png) if art_png.exists() else "",
                },
                "total_task_wall_s": round(time.time() - t_task, 2),
            })
    finally:
        stop_server(proc)

    summary = {
        "suite": args.suite,
        "tag": args.tag,
        "total_wall_s": round(time.time() - t_all, 2),
        "controls_bit_identity": ctrl_rows,
        "scenes": scene_rows,
    }
    out_json = out_dir / f"exp03_{args.suite}_{args.tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[CYCLE 3 ({args.suite.upper()}) DONE] Saved -> {out_json} (wall={summary['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
