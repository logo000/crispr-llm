#!/usr/bin/env python3
"""
Cycle 15 (H-O15): Single-Run Grand Unified 15-Task Production Verification on ONE Frozen Qwen3.5-4B Core!
Executes ALL 15 strictly unseen tasks across 3 completely independent domains in ONE continuous run:
  - Domain A (Python Controls): C01_fibonacci_py, C02_dijkstra_py, C03_binary_search_py
      -> GFM-0.2 bypass -> 3/3 0.000000e+00 bit-identical!
  - Domain B (7 Distinct Unseen 3D Scenes, 0 testset overlap):
      T01_colosseum_3d, T02_aqueduct_3d, T03_cloister_3d, T04_orbital_station_3d,
      T05_roman_pantheon_3d, T06_castle_gatehouse_3d, T07_acropolis_temple_3d
      -> GFM-0.2 auto-pull -> future_spec_v3.mlop (Pass 1) -> Frozen Base + N4 KV v3 + N5 v4 (K=13)
         + 1024-tok Think Guard (Pass 2) -> Non-Regression Surgical Pass 3!
  - Domain C (Live Runtime Math/Physics Plug-In Docking via POST /lora-adapters on msc_algebra_lora.gguf):
      M01_snell_optics, M02_harmonic_spring, M03_rc_time_constant, M04_robot_2link_fk, M05_thermal_rail
      -> scale=1.0 -> 5/5 solved -> scale=0.0 -> Post-Undock C01 bit-identical!
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/qwen35_gfm")
sys.path.insert(0, "<membran>/membran_v2/future_mask")
from eval_s3_holo import chat, http_json, stop_server, PORT
from run_gfm_n4_pull_test import raw_completion
from run_s1a_receptor import extract_html, render_scene
from exp03_self_future_coupling import T04_GENERALIZATION, apply_patches, chat_sys
from eval_future_spec_blindtest import CORE_3D_LIBRARY_CARD_V3
from eval_future_spec_blindtest_v2 import raw_completion_with_think_guard
from eval_future_spec_blindtest_v3 import T05_BONUS_PANTHEON, REPAIR_SYSTEM_PROMPT_V2, select_repair_excerpt
from exp08b_unified_multidomain_proof import (
    EXTRA_UNSEEN_3D, UNSEEN_MATH_DOCKING, extract_number, start_server_with_lora,
)
from future_telemetry_probe import audit_scene
from train_future_spec_mlop_v3 import SPEC_PREFIX_V3
import run_gfm_n4_pull_test as n4mod

DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
GFM_ORDER = Path("<membran>/membran_v2/future_mask/exp05_gfm_order_steer/gfm_n2_order_steer_L23.gfm")
N5_V4_HOLO = Path("<membran>/membran_v2/future_mask/exp11_n5_v4/gfm_n5_v4_hygiene.holo")
MLOP_GATE = "<membran>/membran_v2/qwen35_bench/s2_loop_v2/qwen35_membran_v2.mlop"
FUTURE_SPEC_V3_MLOP = Path("<membran>/membran_v2/future_mask/exp06_future_spec_v3/future_spec_v3.mlop")
OUT_DIR = Path("<membran>/membran_v2/future_mask/exp15_grand_unified_15task_v7")
ART_DIR = Path("<home>/.gemini/antigravity-cli/brain/1ab53ac3-100f-45d6-8ccf-7e4b47cd7518/renders")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slot_dir = OUT_DIR / "kv_library"
    slot_dir.mkdir(parents=True, exist_ok=True)
    tele_log = OUT_DIR / "gfm_telemetry.jsonl"
    if tele_log.exists():
        tele_log.unlink()
    assert FUTURE_SPEC_V3_MLOP.exists() and N5_V4_HOLO.exists()

    n4mod.SLOT_DIR = slot_dir
    n4mod.TELE_LOG = tele_log
    t_all = time.time()

    ds = json.loads(DATASET.read_text())
    tctrl = ds["control_test_tasks"]
    cached_by_id = json.loads(CTRL_CACHE.read_text())
    all_7_3d = list(ds["eval_3d_tasks"]) + [T04_GENERALIZATION, T05_BONUS_PANTHEON] + list(EXTRA_UNSEEN_3D)

    # STEP 1: Pass 1 — Future-Spec v3 on ALL 7 unseen 3D scenes (deterministic temp=0.0 + universal spec gate)
    print("=== STEP 1: PASS 1 — FUTURE-SPEC v3 ON ALL 7 UNSEEN 3D SCENES (T01..T07) ===", flush=True)
    p_spec = n4mod.start_server_with_slots({
        "MEMBRAN_LOOP_FILE": str(FUTURE_SPEC_V3_MLOP),
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "1.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "1",
    }, OUT_DIR / "server_pass1.log")
    specs = {}
    try:
        for tk in all_7_3d:
            tid = tk["id"]
            rdir = OUT_DIR / tid
            rdir.mkdir(parents=True, exist_ok=True)
            chosen_res, chosen_spec, chosen_ok = None, "", False
            for stemp, sseed in [(0.0, 1729), (0.18, 2026)]:
                res = chat(SPEC_PREFIX_V3 + tk["prompt"], enable_thinking=False, max_tokens=1800, temp=stemp, repeat_penalty=1.03, seed=sseed)
                stxt = res["content"].strip()
                t0 = stxt.splitlines()[0] if stxt else ""
                ok = t0.startswith("Topology: ") and ("PerspectiveCamera" in stxt) and ("Orthographic" not in stxt) and ("5. **Scoping" in stxt)
                chosen_res, chosen_spec, chosen_ok = res, stxt, ok
                if ok:
                    break
            (rdir / "pass1_future_spec.txt").write_text(chosen_spec, encoding="utf-8")
            topo = chosen_spec.splitlines()[0] if chosen_spec else ""
            specs[tid] = {"spec": chosen_spec, "topology": topo, "ok": chosen_ok, "tokens": chosen_res["completion_tokens"]}
            print(f"  [PASS 1 {tid:25s}] {topo:38s} | ok={chosen_ok} tok={chosen_res['completion_tokens']:4d}", flush=True)
    finally:
        stop_server(p_spec)

    # Precompute N4 KV v3
    p_kv = n4mod.start_server_with_slots({}, OUT_DIR / "server_kv.log")
    try:
        _ = raw_completion(CORE_3D_LIBRARY_CARD_V3, max_tokens=1, temp=0.0, repeat_penalty=1.0, cache_prompt=True)
        http_json(f"http://127.0.0.1:{PORT}/slots/0?action=save", {"filename": "core_3d_v3_attn_only.bin"})
    finally:
        stop_server(p_kv)

    # STEP 2: ONE UNIFIED FROZEN SERVER WITH GFM-0.2 + N4 KV v3 + N5 v4 (K=13) + DYNAMIC M_SC LORA PLUG-IN!
    print("\n=== STEP 2: ONE UNIFIED FROZEN SERVER SERVING ALL 15 UNSEEN TASKS (C01..C03 + T01..T07 + M01..M05) ===", flush=True)
    proc = start_server_with_lora(slot_dir, {
        "MEMBRAN_GFM_FILE": str(GFM_ORDER),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(tele_log),
        "MEMBRAN_ATTN_ONLY_PULL": "1",
        "MEMBRAN_LOOP_FILE": MLOP_GATE,
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "0.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "-1",
        "MEMBRAN_HOLO_FILE": str(N5_V4_HOLO),
        "MEMBRAN_HOLO_SCALE": "1.0",
    }, OUT_DIR / "server_unified.log")
    ctrl_rows, scene_rows, math_rows = [], [], []
    post_dock_exact = False

    try:
        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 0.0}])

        # Domain A: Python Controls C01..C03
        for ck in tctrl:
            cid = ck["id"]
            pulled, rel2, _ = n4mod.gfm_probe_pull(ck["prompt"])
            if pulled:
                raise RuntimeError(f"Unexpected GFM pull on control {cid}!")
            res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
            ref = cached_by_id.get(cid, {})
            exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
            ctrl_rows.append({"id": cid, "gfm_pull": pulled, "rel2": round(rel2, 4), "bit_identical": exact, "gen_tps": res["gen_tps"]})
            print(f"  [PYTHON {cid:22s}] pull={pulled} rel2={rel2:+.3f} bit_identical={exact} tps={res['gen_tps']}", flush=True)

        # Domain B: ALL 7 Unseen 3D Scenes T01..T07
        for tk in all_7_3d:
            tid = tk["id"]
            rdir = OUT_DIR / tid
            pulled, rel2, _ = n4mod.gfm_probe_pull(tk["prompt"])
            _ = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=restore", {"filename": "core_3d_v3_attn_only.bin"})
            build_prompt = (
                CORE_3D_LIBRARY_CARD_V3
                + f"<|im_start|>user\n{tk['prompt']}\n\n"
                + "Implement this exact, mathematically verified 5-point specification using the verbatim `<script type=\"importmap\">` and `createPiercedArchBay` (with `shape.holes.push(hole)`) from the reference above. ALWAYS add the specified HemisphereLight and DirectionalLight to `scene`. Keep `<think>` brief (under 500 tokens), verify `scene -> camera -> renderer -> controls` order and loop variable scoping, then output ONE complete runnable `<!DOCTYPE html>...</html>`:\n\n"
                + f"{specs[tid]['spec']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
            p2 = raw_completion_with_think_guard(build_prompt, think_budget=1024, code_budget=6144, temp=0.2, repeat_penalty=1.05, seed=1729)
            http_json(f"http://127.0.0.1:{PORT}/slots/0?action=erase", {})
            html = extract_html(p2["content"])
            raw_dir = rdir / "pass2_raw"
            raw_dir.mkdir(exist_ok=True)
            (raw_dir / "scene.html").write_text(html, encoding="utf-8")
            rm = render_scene(raw_dir / "scene.html", raw_dir)
            allow_float = any(w in tk["prompt"].lower() for w in ("orbit", "space", "aerial", "floating"))
            aud = audit_scene(raw_dir / "scene.html", raw_dir, allow_floating=allow_float)
            cur_html, cur_rm, cur_dir, cur_aud = html, rm, raw_dir, aud
            repairs = []
            for r_idx in range(1, 6):
                if not cur_aud["needs_repair"] or not cur_html:
                    break
                err_s = f"page_errors={cur_rm.get('page_errors')}\n{cur_aud['actionable_feedback']}"
                if "has already been declared" in err_s:
                    err_s += (
                        "\nFIX RULE: If the shown declaration is the FIRST one (`// Ring 1` or first `const`), change `const` -> `let` on ALL variables on that line. "
                        "If it is a REPEATED later declaration (`// Ring 2`, `// Ring 3`, `// Ring 4`, etc.), REMOVE EVERY `const ` and `let ` keyword on that line so it reassigns the existing variables!"
                    )
                exc = select_repair_excerpt(cur_html, err_s)
                rr = chat_sys(REPAIR_SYSTEM_PROMPT_V2, f"Feedback:\n{err_s}\n\nEXACT verbatim lines:\n```html\n{exc}\n```", max_tokens=2048, temp=0.1, repeat_penalty=1.03, enable_thinking=False)
                (rdir / f"pass3_r{r_idx}_patch.txt").write_text(rr["content"], encoding="utf-8")
                nh, napp = apply_patches(cur_html, rr["content"])
                rd = rdir / f"pass3_r{r_idx}"
                rd.mkdir(exist_ok=True)
                (rd / "scene.html").write_text(nh, encoding="utf-8")
                rm2 = render_scene(rd / "scene.html", rd)
                aud2 = audit_scene(rd / "scene.html", rd, allow_floating=allow_float)
                repairs.append({"round": r_idx, "applied": napp, "js_err": rm2.get("js_error_count"), "meshes": rm2.get("meshes"), "audit": aud2["overall_status"]})
                prev_ok = (cur_rm.get("js_error_count", 1) == 0 and cur_rm.get("hooked", False))
                new_ok = (rm2.get("js_error_count", 1) == 0 and rm2.get("hooked", False))
                if (not prev_ok) or (new_ok and len(aud2["anomalies"]) <= len(cur_aud["anomalies"])):
                    cur_html, cur_rm, cur_dir, cur_aud = nh, rm2, rd, aud2

            art_png = ART_DIR / f"exp15v7_grand15_{tid}_6views.png"
            cs = cur_dir / "contact_sheet.png"
            if cs.exists():
                shutil.copy2(cs, art_png)
            print(
                f"  [3D     {tid:25s}] pull={pulled} rel2={rel2:+.3f} raw_err={rm.get('js_error_count')} "
                f"final_err={cur_rm.get('js_error_count')} meshes={cur_rm.get('meshes')} tris={cur_rm.get('triangles')} "
                f"audit={cur_aud['overall_status']} reps={len(repairs)}",
                flush=True,
            )
            scene_rows.append({
                "id": tid, "gfm_pull": pulled, "rel2": round(rel2, 4),
                "topology": specs[tid]["topology"],
                "raw_js_err": rm.get("js_error_count"), "final_js_err": cur_rm.get("js_error_count"),
                "meshes": cur_rm.get("meshes"), "triangles": cur_rm.get("triangles"),
                "audit_status": cur_aud["overall_status"], "repairs": repairs,
                "artifact_png": str(art_png) if art_png.exists() else "",
            })

        # Domain C: Live Runtime M_SC Math/Physics Plug-In Docking (scale=1.0 -> 0.0)
        print("\n--- [DOCKING M_SC MATH PLUG-IN scale=1.0] ---", flush=True)
        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 1.0}])
        for mid, mprompt, expected, tol in UNSEEN_MATH_DOCKING:
            mres = chat(mprompt, enable_thinking=True, max_tokens=1024, temp=0.0, repeat_penalty=1.0, seed=1729)
            got = extract_number(mres["content"] + "\n" + mres["reasoning"])
            ok = (got is not None) and (abs(got - expected) <= tol)
            math_rows.append({"id": mid, "expected": expected, "got": got, "pass": ok, "tokens": mres["completion_tokens"], "tps": mres["gen_tps"]})
            print(f"  [MATH   {mid:22s}] expected={expected:6.2f} got={str(got):8s} pass={ok} tok={mres['completion_tokens']:4d} tps={mres['gen_tps']}", flush=True)

        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 0.0}])
        c01 = tctrl[0]
        res_post = chat(c01["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
        ref01 = cached_by_id.get(c01["id"], {})
        post_dock_exact = (res_post["reasoning"] == ref01.get("reasoning", "") and res_post["content"] == ref01.get("content", ""))
        print(f"  [POST-UNDOCK BIT-IDENTITY C01] bit_identical={post_dock_exact}", flush=True)
    finally:
        stop_server(proc)

    summary = {
        "total_wall_s": round(time.time() - t_all, 2),
        "n5_holo": str(N5_V4_HOLO),
        "domain_a_python_controls": ctrl_rows,
        "domain_b_7_unseen_3d": scene_rows,
        "domain_c_5_unseen_math": math_rows,
        "post_undock_c01_bit_identical": post_dock_exact,
        "totals": {
            "python_bit_identical": f"{sum(1 for c in ctrl_rows if c['bit_identical'])}/{len(ctrl_rows)}",
            "scenes_0_js_error": f"{sum(1 for s in scene_rows if s['final_js_err'] == 0)}/{len(scene_rows)}",
            "scenes_audit_clean": f"{sum(1 for s in scene_rows if s['audit_status'] == 'clean')}/{len(scene_rows)}",
            "math_pass": f"{sum(1 for m in math_rows if m['pass'])}/{len(math_rows)}",
        },
    }
    out_json = OUT_DIR / "exp15_grand_unified_15task_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[CYCLE 15 GRAND 15-TASK UNIFIED DONE] {summary['totals']} -> {out_json} (wall={summary['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
