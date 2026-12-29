#!/usr/bin/env python3
"""
MEMBRAN Rev 3.1 — Zero-Prose Typed Python `.pyi` Stub + Executable Micro-Call-Ledger Sidechain Compiler.
Fixes table-only OOP class hallucination (`StratosVault()`) while stripping ~70% Plain-English documentation prose!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/rev28_silent_cracker")
import cassette_v2_compiler as cv2


def compile_typed_pyi_sidechain(api_name: str, spec_text: str) -> str:
    parsed = cv2.parse_api_spec_v2(spec_text, api_name_hint=api_name, profile=cv2.ORTHOGONAL_PROFILES["none"])
    pitfalls = cv2.synthesize_contrastive_pitfalls(parsed, profile=cv2.ORTHOGONAL_PROFILES["none"])

    lines: list[str] = [
        f"<|im_start|>user\n```python",
        f"# MODULE: {api_name} (PROCEDURAL MODULE FUNCTIONS ONLY — NO CLASSES!)",
        f"import {api_name}",
    ]
    # 1. Exact constants & enums as valid Python assignments
    for k, v in parsed.scalar_constants.items():
        lines.append(f"{api_name}.{k} = {v}")
    for k, v in parsed.enums.items():
        lines.append(f"{api_name}.{k} = {v}")

    # 2. Exception signature
    if parsed.exception_class:
        codes = ", ".join(repr(c) for c in parsed.error_codes)
        eargs = parsed.exception_args if isinstance(parsed.exception_args, str) else ", ".join(parsed.exception_args)
        lines.append(f"# raises {api_name}.{parsed.exception_class}({eargs}) | .code in {{{codes}}}")

    # 3. Exact procedural function signatures + return keys + mutation/formula/fault contract
    lines.append("# FUNCTIONS:")
    for fn in parsed.functions:
        sig = f"{api_name}.{fn.call_signature}"
        meta_parts = [f"role={fn.role}", f"ret={fn.return_type}"]
        if fn.in_place and fn.in_place != "NO":
            meta_parts.append(f"in_place={fn.in_place}")
        if fn.snapshot_vs_live and fn.snapshot_vs_live not in ("PURE", "LIVE_ROOT"):
            meta_parts.append(f"snap={fn.snapshot_vs_live}")
        if fn.formula_hint:
            meta_parts.append(f"formula=({fn.formula_hint})")
        if fn.error_codes:
            meta_parts.append(f"raises={','.join(fn.error_codes)}")
        lines.append(f"def {sig}: ...  # {' | '.join(meta_parts)}")

    # 4. Anti-Trap executable call rules (WRONG vs RIGHT)
    lines.append("# ANTI_TRAP:")
    for pf in pitfalls:
        lines.append(f"# {pf}" if isinstance(pf, str) else f"# {pf.trap_id}: WRONG `{pf.wrong_snippet}` | RIGHT `{pf.right_snippet}`")

    lines.append("```<|im_end|>\n")
    return "\n".join(lines)


def main() -> None:
    specs = cv2.load_all_six_api_specs()
    out = {}
    for api, info in specs.items():
        txt = compile_typed_pyi_sidechain(api, info["spec"])
        out[api] = txt
        print(f"{api:18s}: typed_pyi={len(txt):4d} chars (vs raw_spec={len(info['spec']):4d} chars, {100.0*len(txt)/len(info['spec']):4.1f}%)")
    dest = Path("/tmp/rev31_star_ape/sidechains_typed_pyi_all6.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SAVED:", dest)
    print("\n--- SAMPLE stratos_vault ---")
    print(out["stratos_vault"][:1400])


if __name__ == "__main__":
    main()
