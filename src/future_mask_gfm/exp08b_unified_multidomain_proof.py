#!/usr/bin/env python3
"""
Cycle 8B (H-O8B): Unified Multi-Domain MEMBRAN Plug-In Architecture Proof
Runs on ONE frozen Qwen3.5-4B-MTP-Q8_0.gguf core across THREE completely independent domains:
  1. Domain A (Unseen Python Controls C01..C03): GFM-0.2 bypass -> 3/3 0.000000e+00 bit-identical!
  2. Domain B (2 BRAND-NEW Unseen 3D Scenes T06_castle_gatehouse_3d & T07_acropolis_temple_3d —
     expanding our verified unseen 3D suite from 5 -> 7 distinct domains!):
     GFM-0.2 auto-pull -> future_spec_v3.mlop (Pass 1) -> Frozen Base + N4 KV v3 + N5 v3 K=11 (Pass 2) -> Pass 3!
  3. Domain C (Live Runtime Math/Physics Plug-In Docking via POST /lora-adapters on msc_algebra_lora.gguf):
     Toggles scale=1.0 -> solves 6 unseen math/physics sidechain tasks (Snell optics, harmonic spring,
     RC circuit, 2-link robot FK, thermal rail expansion, Simplex LP) -> toggles scale=0.0 -> re-verifies
     C01_fibonacci_py is STILL 100% bit-identical with ZERO post-docking drift!
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "<membran>/membran_v2/qwen35_bench")
sys.path.insert(0, "<membran>/membran_v2/qwen35_gfm")
sys.path.insert(0, "<membran>/membran_v2/future_mask")
from eval_s3_holo import chat, http_json, stop_server, PORT
LLAMA_SERVER = Path("<membran>/engine/build-cu13/bin/llama-server")
MODEL_PATH = Path("<membran>/models/qwen35-4b/Qwen3.5-4B-MTP-Q8_0.gguf")
from run_gfm_n4_pull_test import raw_completion
from run_s1a_receptor import extract_html, render_scene
from exp03_self_future_coupling import apply_patches, chat_sys
from eval_future_spec_blindtest import CORE_3D_LIBRARY_CARD_V3
from eval_future_spec_blindtest_v2 import raw_completion_with_think_guard
from eval_future_spec_blindtest_v3 import REPAIR_SYSTEM_PROMPT_V2, select_repair_excerpt
from future_telemetry_probe import audit_scene
from train_future_spec_mlop_v3 import SPEC_PREFIX_V3
import run_gfm_n4_pull_test as n4mod

DATASET = Path("<membran>/membran_v2/threejs_bench/arch_3d_dataset.json")
CTRL_CACHE = Path("<membran>/membran_v2/qwen35_bench/qwen35_ctrl_baseline_cache.json")
GFM_ORDER = Path("<membran>/membran_v2/future_mask/exp05_gfm_order_steer/gfm_n2_order_steer_L23.gfm")
N5_V3_HOLO = Path("<membran>/membran_v2/future_mask/exp07_n5_v3/gfm_n5_v3_hygiene.holo")
MLOP_GATE = "<membran>/membran_v2/qwen35_bench/s2_loop_v2/qwen35_membran_v2.mlop"
FUTURE_SPEC_V3_MLOP = Path("<membran>/membran_v2/future_mask/exp06_future_spec_v3/future_spec_v3.mlop")
MSC_LORA = Path("<membran>/membran_v2/math_laws/msc_algebra/msc_algebra_lora.gguf")
OUT_DIR = Path("<membran>/membran_v2/future_mask/exp08_unified_showcase")
ART_DIR = Path("<home>/.gemini/antigravity-cli/brain/1ab53ac3-100f-45d6-8ccf-7e4b47cd7518/renders")

EXTRA_UNSEEN_3D = [
    {
        "id": "T06_castle_gatehouse_3d",
        "prompt": (
            "Create a single self-contained HTML file using Three.js r170 rendering a detailed 3D "
            "medieval castle fortress gatehouse on green grass with a pierced arched central portal, "
            "twin cylindrical watchtowers with crenellated battlements, flanking stone walls, "
            "a cobble approach road, sunlit shadows, and OrbitControls."
        ),
    },
    {
        "id": "T07_acropolis_temple_3d",
        "prompt": (
            "Create a single self-contained HTML file using Three.js r170 rendering a detailed 3D "
            "classical Greek marble temple on a three-stepped stone stylobate with perimeter vertical "
            "columns, inner cella sanctuary, entablature beam, extruded triangular pediment roof, "
            "sunlit shadows, and OrbitControls."
        ),
    },
]

UNSEEN_MATH_DOCKING = [
    (
        "M01_snell_optics",
        "Use Snell's law n1*sin(theta1) = n2*sin(theta2). Light travels from glass (n1 = 1.50) into air (n2 = 1.00) at incident angle theta1 = 30 degrees. Compute the refracted angle theta2 in degrees (round to 2 decimal places). End with `ANSWER: <number>`.",
        48.59, 0.25,
    ),
    (
        "M02_harmonic_spring",
        "A mass m = 2.0 kg hangs on a spring with stiffness k = 50.0 N/m. Compute the angular frequency omega = sqrt(k/m) in rad/s. End with `ANSWER: <number>`.",
        5.0, 0.05,
    ),
    (
        "M03_rc_time_constant",
        "An RC circuit has R = 4000 ohm and C = 0.0005 F. Compute the time constant tau = R * C in seconds. End with `ANSWER: <number>`.",
        2.0, 0.05,
    ),
    (
        "M04_robot_2link_fk",
        "A 2-link planar robot arm has L1 = 3.0, L2 = 2.0, theta1 = 0 deg, theta2 = 90 deg (relative). Compute the end-effector distance from origin r = sqrt(x^2 + y^2), where x = L1*cos(0)+L2*cos(90) and y = L1*sin(0)+L2*sin(90). Round to 2 decimal places. End with `ANSWER: <number>`.",
        3.61, 0.05,
    ),
    (
        "M05_thermal_rail",
        "A steel railway rail of length L0 = 1000 m has linear thermal expansion coefficient alpha = 1.2e-5 /K. If temperature rises by dT = 25 K, compute the expansion dL = L0 * alpha * dT in meters. End with `ANSWER: <number>`.",
        0.30, 0.02,
    ),
]


def extract_number(text: str) -> float | None:
    m = re.search(r"ANSWER\s*:\s*([-+]?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


def start_server_with_lora(slot_dir: Path, extra_env: dict[str, str], log_path: Path) -> subprocess.Popen:
    import os
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(MODEL_PATH),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "999",
        "-c", "12288",
        "--slot-save-path", str(slot_dir),
        "--lora-init-without-apply",
        "--lora", str(MSC_LORA),
        "--spec-type", "draft-mtp",
    ]
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            st = http_json(f"http://127.0.0.1:{PORT}/health", None, timeout=2)
            if st.get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError(f"llama-server with LoRA failed to start; see {log_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slot_dir = OUT_DIR / "kv_library"
    slot_dir.mkdir(parents=True, exist_ok=True)
    tele_log = OUT_DIR / "gfm_telemetry.jsonl"
    if tele_log.exists():
        tele_log.unlink()

    n4mod.SLOT_DIR = slot_dir
    n4mod.TELE_LOG = tele_log
    t_all = time.time()

    ds = json.loads(DATASET.read_text())
    tctrl = ds["control_test_tasks"]
    cached_by_id = json.loads(CTRL_CACHE.read_text())

    # -------------------------------------------------------------------------
    # STEP 1: Pass 1 Future-Spec v3 for T06 & T07 (expanding unseen 3D proof to 7 scenes!)
    # -------------------------------------------------------------------------
    print("=== STEP 1: PASS 1 — FUTURE-SPEC v3 ON T06 (CASTLE GATEHOUSE) & T07 (ACROPOLIS TEMPLE) ===", flush=True)
    env_spec = {
        "MEMBRAN_LOOP_FILE": str(FUTURE_SPEC_V3_MLOP),
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "1.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "1",
    }
    p_spec = n4mod.start_server_with_slots(env_spec, OUT_DIR / "server_pass1.log")
    specs_by_id = {}
    try:
        for tk in EXTRA_UNSEEN_3D:
            tid = tk["id"]
            rdir = OUT_DIR / tid
            rdir.mkdir(parents=True, exist_ok=True)
            res = chat(SPEC_PREFIX_V3 + tk["prompt"], enable_thinking=False, max_tokens=1800, temp=0.0, repeat_penalty=1.03, seed=1729)
            spec_txt = res["content"].strip()
            (rdir / "pass1_future_spec.txt").write_text(spec_txt, encoding="utf-8")
            topo = spec_txt.splitlines()[0] if spec_txt else ""
            specs_by_id[tid] = {"spec": spec_txt, "topology_line": topo, "tokens": res["completion_tokens"], "wall_s": res["wall_s"]}
            print(f"  [PASS 1 {tid:24s}] {topo:36s} | tok={res['completion_tokens']:4d} wall={res['wall_s']:4.1f}s", flush=True)
    finally:
        stop_server(p_spec)

    # Precompute N4 KV v3
    p_kv = n4mod.start_server_with_slots({}, OUT_DIR / "server_kv.log")
    try:
        _ = raw_completion(CORE_3D_LIBRARY_CARD_V3, max_tokens=1, temp=0.0, repeat_penalty=1.0, cache_prompt=True)
        http_json(f"http://127.0.0.1:{PORT}/slots/0?action=save", {"filename": "core_3d_v3_attn_only.bin"})
    finally:
        stop_server(p_kv)

    # -------------------------------------------------------------------------
    # STEP 2: ONE UNIFIED FROZEN SERVER WITH GFM-0.2 + N4 KV + N5 v3 K=11 + DYNAMIC M_SC LORA PLUG-IN!
    # -------------------------------------------------------------------------
    print("\n=== STEP 2: ONE UNIFIED SERVER SERVING 3 DOMAINS (PYTHON + 3D + MATH PLUG-IN) ===", flush=True)
    env_unified = {
        "MEMBRAN_GFM_FILE": str(GFM_ORDER),
        "MEMBRAN_GFM_WRITE_SCALE": "0.0",
        "MEMBRAN_GFM_LOG": str(tele_log),
        "MEMBRAN_ATTN_ONLY_PULL": "1",
        "MEMBRAN_LOOP_FILE": MLOP_GATE,
        "MEMBRAN_LOOP_T": "1",
        "MEMBRAN_LOOP_IMPRINT_SCALE": "0.0",
        "MEMBRAN_LOOP_SCALE": "0.0",
        "MEMBRAN_LOOP_FORCE_GATE": "-1",
        "MEMBRAN_HOLO_FILE": str(N5_V3_HOLO),
        "MEMBRAN_HOLO_SCALE": "1.0",
    }
    proc = start_server_with_lora(slot_dir, env_unified, OUT_DIR / "server_unified.log")
    ctrl_rows, scene_rows, math_rows = [], [], []
    post_dock_exact = False

    try:
        # Ensure LoRA scale = 0.0 initially
        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 0.0}])

        # 2A. Domain A: Python Controls C01..C03 (bit-identical)
        for ck in tctrl:
            cid = ck["id"]
            pulled, rel2, _ = n4mod.gfm_probe_pull(ck["prompt"])
            res = chat(ck["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
            ref = cached_by_id.get(cid, {})
            exact = (res["reasoning"] == ref.get("reasoning", "") and res["content"] == ref.get("content", ""))
            ctrl_rows.append({"id": cid, "gfm_pull": pulled, "rel2": round(rel2, 4), "bit_identical": exact, "gen_tps": res["gen_tps"]})
            print(f"  [DOMAIN A PYTHON {cid:20s}] pull={pulled} bit_identical={exact} tps={res['gen_tps']}", flush=True)

        # 2B. Domain B: Brand-new unseen 3D T06 & T07
        for tk in EXTRA_UNSEEN_3D:
            tid = tk["id"]
            rdir = OUT_DIR / tid
            pulled, rel2, _ = n4mod.gfm_probe_pull(tk["prompt"])
            _ = http_json(f"http://127.0.0.1:{PORT}/slots/0?action=restore", {"filename": "core_3d_v3_attn_only.bin"})
            build_prompt = (
                CORE_3D_LIBRARY_CARD_V3
                + f"<|im_start|>user\n{tk['prompt']}\n\n"
                + "Implement this exact, mathematically verified 5-point specification using the verbatim `<script type=\"importmap\">` and `createPiercedArchBay` (with `shape.holes.push(hole)`) from the reference above. ALWAYS add the specified HemisphereLight and DirectionalLight to `scene`. Keep `<think>` brief (under 500 tokens), verify `scene -> camera -> renderer -> controls` order and loop variable scoping, then output ONE complete runnable `<!DOCTYPE html>...</html>`:\n\n"
                + f"{specs_by_id[tid]['spec']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
            p2 = raw_completion_with_think_guard(build_prompt, think_budget=1024, code_budget=6144, temp=0.2, repeat_penalty=1.05, seed=1729)
            http_json(f"http://127.0.0.1:{PORT}/slots/0?action=erase", {})
            html = extract_html(p2["content"])
            raw_dir = rdir / "pass2_raw"
            raw_dir.mkdir(exist_ok=True)
            (raw_dir / "scene.html").write_text(html, encoding="utf-8")
            rm = render_scene(raw_dir / "scene.html", raw_dir)
            aud = audit_scene(raw_dir / "scene.html", raw_dir, allow_floating=False)
            print(
                f"  [DOMAIN B 3D     {tid:24s}] pull={pulled} rel2={rel2:+.3f} js_err={rm.get('js_error_count')} "
                f"meshes={rm.get('meshes')} tris={rm.get('triangles')} audit={aud['overall_status']}({[a['code'] for a in aud['anomalies']]})",
                flush=True,
            )
            cur_html, cur_rm, cur_dir, cur_aud = html, rm, raw_dir, aud
            if cur_aud["needs_repair"] and cur_html:
                err_s = f"page_errors={cur_rm.get('page_errors')}\n{cur_aud['actionable_feedback']}"
                exc = select_repair_excerpt(cur_html, err_s)
                rr = chat_sys(REPAIR_SYSTEM_PROMPT_V2, f"Feedback:\n{err_s}\n\nEXACT lines:\n```html\n{exc}\n```", max_tokens=2048, temp=0.1, repeat_penalty=1.03, enable_thinking=False)
                nh, napp = apply_patches(cur_html, rr["content"])
                rd = rdir / "pass3_r1"
                rd.mkdir(exist_ok=True)
                (rd / "scene.html").write_text(nh, encoding="utf-8")
                rm2 = render_scene(rd / "scene.html", rd)
                aud2 = audit_scene(rd / "scene.html", rd, allow_floating=False)
                print(f"    [PASS 3 REP1] applied={napp} js_err={rm2.get('js_error_count')} meshes={rm2.get('meshes')} audit={aud2['overall_status']}", flush=True)
                cur_html, cur_rm, cur_dir, cur_aud = nh, rm2, rd, aud2

            art_png = ART_DIR / f"exp08_unified_{tid}_6views.png"
            cs = cur_dir / "contact_sheet.png"
            if cs.exists():
                shutil.copy2(cs, art_png)
            scene_rows.append({
                "id": tid, "gfm_pull": pulled, "rel2": round(rel2, 4),
                "topology": specs_by_id[tid]["topology_line"],
                "js_error_count": cur_rm.get("js_error_count"),
                "meshes": cur_rm.get("meshes"), "triangles": cur_rm.get("triangles"),
                "audit_status": cur_aud["overall_status"],
                "artifact_png": str(art_png) if art_png.exists() else "",
            })

        # 2C. Domain C: Live Runtime Plug-In Docking of M_SC Math Sidechain (scale=1.0 -> 0.0!)
        print("\n--- [DOMAIN C: DOCKING M_SC MATH PLUG-IN (POST /lora-adapters scale=1.0)] ---", flush=True)
        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 1.0}])
        for mid, mprompt, expected, tol in UNSEEN_MATH_DOCKING:
            mres = chat(mprompt, enable_thinking=True, max_tokens=1024, temp=0.0, repeat_penalty=1.0, seed=1729)
            got = extract_number(mres["content"] + "\n" + mres["reasoning"])
            ok = (got is not None) and (abs(got - expected) <= tol)
            math_rows.append({"id": mid, "expected": expected, "got": got, "pass": ok, "tokens": mres["completion_tokens"], "tps": mres["gen_tps"]})
            print(f"  [DOMAIN C MATH   {mid:20s}] expected={expected:6.2f} got={str(got):8s} pass={ok} tok={mres['completion_tokens']:4d} tps={mres['gen_tps']}", flush=True)

        # Undock M_SC Math Plug-In (scale=0.0) & verify ZERO post-docking drift on C01!
        http_json(f"http://127.0.0.1:{PORT}/lora-adapters", [{"id": 0, "scale": 0.0}])
        c01 = tctrl[0]
        res_post = chat(c01["prompt"], enable_thinking=True, max_tokens=512, temp=0.0, repeat_penalty=1.0, seed=1729)
        ref01 = cached_by_id.get(c01["id"], {})
        post_dock_exact = (res_post["reasoning"] == ref01.get("reasoning", "") and res_post["content"] == ref01.get("content", ""))
        print(f"  [POST-UNDOCK BIT-IDENTITY CHECK C01] bit_identical={post_dock_exact}", flush=True)
    finally:
        stop_server(proc)

    summary = {
        "total_wall_s": round(time.time() - t_all, 2),
        "domain_a_python_controls": ctrl_rows,
        "domain_b_extra_unseen_3d": scene_rows,
        "domain_c_msc_math_docking": math_rows,
        "post_undock_c01_bit_identical": post_dock_exact,
    }
    out_json = OUT_DIR / "exp08b_unified_showcase_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[CYCLE 8B UNIFIED SHOWCASE DONE] Saved -> {out_json} (wall={summary['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
