#!/usr/bin/env python3
"""
Idempotent C++ patcher for MEMBRAN V51d — Backtrack- & Loop-Escalated Dark-Space Commitment (Strict Track R1 Single-Pass).

Patches `membran_qwen35_runtime.hpp` and `membran_qwen35_bench.cpp` in-place:
  - Opt-in via JSONL fields `v51d_escalate_max` (default 1.0 = 100% bit-identical to V51c_ramp!), `v51d_min_steps` (default 3072),
    `v51d_recheck_step` (0.15), `v51d_dry_step` (0.015), `v51d_len_step` (0.25).
  - Passively detects compulsive self-doubt/recheck phrases ("double check", "re-verify", "reverify", "sanity check",
    "check again", "re-read", "hold on", "wait,") inside `<think>` + Think-DRY hits and smoothly escalates `alpha_commit`
    inside rank-1 P_null dark space (zero weight edits, zero hard logit gates, zero harm on short/off-domain traces).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def patch_files(repo_root: Path) -> None:
    hpp = repo_root / "tools/membran-qwen35-bench/membran_qwen35_runtime.hpp"
    cpp = repo_root / "tools/membran-qwen35-bench/membran_qwen35_bench.cpp"
    assert hpp.exists() and cpp.exists(), f"Missing C++ files under {repo_root}"

    htxt = hpp.read_text(encoding="utf-8")
    if "let's check" not in htxt and "v51d_escalate_max" in htxt:
        # Upgrade V51d v1 -> v2 trigger list in-place
        old_trig = (
            '        static const char * kTriggers[] = {\n'
            '            "double check", "re-verify", "reverify", "sanity check",\n'
            '            "check again", "re-read", "hold on", "wait,"\n'
            '        };'
        )
        new_trig = (
            '        static const char * kTriggers[] = {\n'
            '            "double check", "re-verify", "reverify", "sanity check",\n'
            '            "check again", "re-read", "hold on", "wait,",\n'
            '            "let\'s check", "let\'s verify", "wait.", "let me check"\n'
            '        };'
        )
        assert old_trig in htxt, "Could not find V51d v1 kTriggers to upgrade"
        htxt = htxt.replace(old_trig, new_trig, 1)
        hpp.write_text(htxt, encoding="utf-8")
        print(f"UPGRADED V51d v1 -> v2 triggers in {hpp}")
    elif "v51d_escalate_max" not in htxt:
        # 1. BatchSlotConfig fields
        t1 = "    float       think_ace_scale         = 0.0f;"
        r1 = (
            "    float       think_ace_scale         = 0.0f;\n"
            "    float       v51d_escalate_max       = 1.0f;\n"
            "    int32_t     v51d_min_steps          = 3072;\n"
            "    float       v51d_recheck_step       = 0.15f;\n"
            "    float       v51d_dry_step           = 0.015f;\n"
            "    float       v51d_len_step           = 0.25f;"
        )
        assert t1 in htxt, "Could not find think_ace_scale in BatchSlotConfig"
        htxt = htxt.replace(t1, r1, 1)

        # 2. BatchSlotState fields
        t2 = "    int32_t              think_dry_hits      = 0;"
        r2 = (
            "    int32_t              think_dry_hits      = 0;\n"
            "    int32_t              recheck_hits        = 0;\n"
            "    std::string          recheck_tail;"
        )
        assert t2 in htxt, "Could not find think_dry_hits in BatchSlotState"
        htxt = htxt.replace(t2, r2, 1)

        # 3. compute_membran_params + observe_piece_for_recheck
        t3 = "        p.alpha_commit = ramp.commit_alpha(!think_closed, think_steps);"
        r3 = (
            "        float mult = 1.0f;\n"
            "        if (!think_closed && cfg.v51d_escalate_max > 1.0f && think_steps >= cfg.v51d_min_steps) {\n"
            "            const float ex_rc  = (float) std::max(0, recheck_hits - 3);\n"
            "            const float ex_dry = (float) std::max(0, think_dry_hits - 12);\n"
            "            const float ex_len = std::max(0.0f, (float) (think_steps - cfg.v51d_min_steps) / 4096.0f);\n"
            "            mult = std::min(cfg.v51d_escalate_max, 1.0f + cfg.v51d_recheck_step * ex_rc + cfg.v51d_dry_step * ex_dry + cfg.v51d_len_step * ex_len);\n"
            "        }\n"
            "        p.alpha_commit = ramp.commit_alpha(!think_closed, think_steps) * mult;"
        )
        assert t3 in htxt, "Could not find alpha_commit line in compute_membran_params"
        htxt = htxt.replace(t3, r3, 1)

        t4 = "    bool should_think_purge(const BatchSlotConfig & cfg, bool just_closed_think) const {"
        r4 = (
            "    void observe_piece_for_recheck(const std::string & piece, const BatchSlotConfig & cfg) {\n"
            "        if (think_closed || cfg.v51d_escalate_max <= 1.0f || piece.empty()) return;\n"
            "        for (char c : piece) {\n"
            "            recheck_tail.push_back((c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c);\n"
            "        }\n"
            "        static const char * kTriggers[] = {\n"
            "            \"double check\", \"re-verify\", \"reverify\", \"sanity check\",\n"
            "            \"check again\", \"re-read\", \"hold on\", \"wait,\",\n"
            "            \"let's check\", \"let's verify\", \"wait.\", \"let me check\"\n"
            "        };\n"
            "        for (const char * trig : kTriggers) {\n"
            "            if (recheck_tail.find(trig) != std::string::npos) {\n"
            "                ++recheck_hits;\n"
            "                recheck_tail.clear();\n"
            "                return;\n"
            "            }\n"
            "        }\n"
            "        if (recheck_tail.size() > 36) {\n"
            "            recheck_tail.erase(0, recheck_tail.size() - 36);\n"
            "        }\n"
            "    }\n\n"
            "    bool should_think_purge(const BatchSlotConfig & cfg, bool just_closed_think) const {"
        )
        assert t4 in htxt, "Could not find should_think_purge in BatchSlotState"
        htxt = htxt.replace(t4, r4, 1)
        hpp.write_text(htxt, encoding="utf-8")
        print(f"PATCHED {hpp}")
    else:
        print(f"ALREADY PATCHED {hpp}")

    ctxt = cpp.read_text(encoding="utf-8")
    if "v51d_escalate_max" not in ctxt:
        # 1. Feed decoded token piece to passive recheck observer in run_batch_b8_tasks
        c1 = "            const auto upd = st.on_token_sampled(\n                (int32_t) next_tok, sp.second, step_conf, (int32_t) think_close_id, is_eog, cfg.max_new_tokens);"
        rc1 = (
            "            const auto upd = st.on_token_sampled(\n"
            "                (int32_t) next_tok, sp.second, step_conf, (int32_t) think_close_id, is_eog, cfg.max_new_tokens);\n"
            "            if (!st.think_closed && cfg.v51d_escalate_max > 1.0f) {\n"
            "                char pbuf[128];\n"
            "                const int32_t plen = llama_token_to_piece(vocab, next_tok, pbuf, (int32_t) sizeof(pbuf), 0, true);\n"
            "                if (plen > 0) st.observe_piece_for_recheck(std::string(pbuf, (size_t) std::min<int32_t>(plen, (int32_t) sizeof(pbuf))), cfg);\n"
            "            }"
        )
        assert c1 in ctxt, "Could not find st.on_token_sampled in run_batch_b8_tasks"
        ctxt = ctxt.replace(c1, rc1, 1)

        # 2. JSONL config parsing in main()
        c2 = '                    cfg.think_ace_scale         = t.value("think_ace_scale", 0.0f);'
        rc2 = (
            '                    cfg.think_ace_scale         = t.value("think_ace_scale", 0.0f);\n'
            '                    cfg.v51d_escalate_max       = t.value("v51d_escalate_max", 1.0f);\n'
            '                    cfg.v51d_min_steps          = t.value("v51d_min_steps", 3072);\n'
            '                    cfg.v51d_recheck_step       = t.value("v51d_recheck_step", 0.15f);\n'
            '                    cfg.v51d_dry_step           = t.value("v51d_dry_step", 0.015f);\n'
            '                    cfg.v51d_len_step           = t.value("v51d_len_step", 0.25f);'
        )
        assert c2 in ctxt, "Could not find cfg.think_ace_scale parsing in main()"
        ctxt = ctxt.replace(c2, rc2, 1)
        cpp.write_text(ctxt, encoding="utf-8")
        print(f"PATCHED {cpp}")
    else:
        print(f"ALREADY PATCHED {cpp}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("/content/llama_cpp_membran_qwen35"))
    args = ap.parse_args()
    patch_files(args.repo)
    print("OK run=apply_v51d_cpp_patch")


if __name__ == "__main__":
    main()
