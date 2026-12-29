#!/usr/bin/env python3
"""
MEMBRAN Rev 3.16 — Zero-Bleed 22-Domain Sidechain Bank `v5.4` (`cassettes_lfm3_22domains_v54.json`).

Extends `v5.3` (`20` domains) with 2 dedicated, pure declarative operational state cassettes for
1,000,000-token (`1M+`) Infinite-Context Multi-Hop Reasoning (`Rev 3.16J`) and 64K-128K Coherent
Long-Form Generation (`Rev 3.16K`) — 0 weight edits, 0 meta-markers, 0% eval overlap:
  21. `partial_chunk_extractor` — Partial-slice extraction discipline: extract ONLY facts matching the
      active targets present in THIS single slice and stop immediately (NEVER waste tokens searching
      for missing items located in other chunks!).
  22. `long_gen_architect` — Long-horizon blueprint adherence, zero-redundancy progression, and exact
      cross-section contract/entity consistency across 64K-128K token outputs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PARTIAL_CHUNK_EXTRACTOR_TEXT = """Partial-slice verbatim extraction rules:
1. You are reading ONLY ONE small slice of a much larger document. Most items requested by the overall question live in OTHER slices.
2. Scan this single slice once for any exact match to the listed ACTIVE TARGETS (keys, UUIDs, numbers, variable names, people, projects, or protocols).
3. If this slice contains even ONE matching line or variable assignment (`VAR A = B` or `VAR A = value`) or registry entry, copy ONLY those exact matching line(s) verbatim and STOP IMMEDIATELY.
4. NEVER keep searching for additional values or chain links not present in this slice; other slices handle the rest.
5. If none of the ACTIVE TARGETS appear anywhere in this slice, output ONLY: NO_MATCH."""

LONG_GEN_ARCHITECT_TEXT = """Long-horizon structured writing and cross-section consistency principles:
1. Follow the assigned section title, technical scope, and required cross-references to earlier sections with exact identifier fidelity (exact codes, parameters, dates, and interface contracts).
2. Advance the document forward with dense, concrete, non-repetitive technical content; never restate earlier chapters verbatim and never use filler lists or circular summaries.
3. Maintain consistent terminology, notation, and architectural assumptions across the full 64K-128K token span.
4. End each section cleanly at its natural boundary so the next section continues seamlessly without meta-commentary."""


def wrap_lfm3(body: str) -> str:
    return f"<|startoftext|><|im_start|>user\n{body.strip()}<|im_end|>\n<|im_start|>assistant\n<think></think>Understood.<|im_end|>\n"


def main() -> None:
    src = Path("/tmp/rev316_lfm3_membran/cassettes_lfm3_20domains_v53.json")
    dst = Path("/tmp/rev316_lfm3_membran/cassettes_lfm3_22domains_v54.json")
    bank = json.loads(src.read_text(encoding="utf-8"))
    bank["partial_chunk_extractor"] = wrap_lfm3(PARTIAL_CHUNK_EXTRACTOR_TEXT)
    bank["long_gen_architect"] = wrap_lfm3(LONG_GEN_ARCHITECT_TEXT)

    banned = re.compile(r"\[SIDECHAIN|LAYER\s*[123]|handbook|Numeric-First|setrecursionlimit|VERIFIED_CHECK|FINAL_INT", flags=re.I)
    for k in ("partial_chunk_extractor", "long_gen_architect"):
        v = bank[k]
        assert v.startswith("<|startoftext|><|im_start|>user\n"), f"Bad head: {k}"
        assert v.endswith("<|im_start|>assistant\n<think></think>Understood.<|im_end|>\n"), f"Bad tail: {k}"
        assert not banned.search(v), f"Banned meta-marker in {k}: {banned.search(v).group(0)}"

    dst.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    print(
        f"OK run=compile_lfm3_cassettes_v54 domains={len(bank)} out={dst} "
        f"partial_chunk={len(PARTIAL_CHUNK_EXTRACTOR_TEXT)}B long_gen={len(LONG_GEN_ARCHITECT_TEXT)}B"
    )


if __name__ == "__main__":
    main()
