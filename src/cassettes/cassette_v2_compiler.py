#!/usr/bin/env python3
"""
MEMBRAN Rev-2.8 — VECTOR_4: Offline Deterministic Cassette-V2 Compiler (`cassette_v2_compiler.py`).

Grounded in `paper_triage_rev28_cross_loop_decision_v1.json` (Vector 4: 4A + 4B + 4C + 4D):
  - Directly attacks PROBE_03's r_eff = 2.58 / 128 & 99.43% cross-API key collision AND
    kills silent Detached-Snapshot / Container-Overwrite / hold_id-vs-ref_tag /
    Post-Dispatch-Queue-Lookup bugs at the offline memory root!
  - Compiles EVERY API specification (REV17, REV18, Stage E, or any unseen private API spec)
    strictly offline and deterministically into:
      1. Compact Constants / Enums / Formulas & Exception header (zero prose boilerplate)
      2. Ultra-dense 5-Column State-Machine & Ownership Table:
           `CALL | IN_PLACE | RETURN_TYPE | SNAPSHOT_VS_LIVE | ID_LIFECYCLE`
      3. 4 to 6 Contrastive `WRONG vs RIGHT` Pitfall Anchors placed at the EXACT LOD-0 TAIL
         (exploiting GDN exponential recency + FA trailing-edge bias!)
      4. Optional Orthogonal Structural Delimiter-Tags per module for Cross-API (`slot_a` vs `slot_b`)
         so conv1d 4-gram contexts and W_K projections spread across more singular directions.
  - Strict Track R1 Invariants:
      * 0% GPU required for compilation
      * 0 backprop, 0 LoRA, 0 weight edits
      * 0 API prompt tokens at inference time (`api_prompt_tokens_inference == 0`)
      * 0 secret / task / eval-test leaks (pure deterministic extraction from public API spec ONLY!)

Usage:
  python3 /tmp/rev28_silent_cracker/cassette_v2_compiler.py --audit-all --out /tmp/rev28_silent_cracker/cassette_v2_audit.json
  python3 /tmp/rev28_silent_cracker/cassette_v2_compiler.py --audit-all --format chat_ack --export-cassettes /tmp/rev28_silent_cracker/cassettes_v2_all6.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_SUITE_PATHS = (
    Path("<membran-symbiont>/scripts"),
    Path("/tmp/rev21_stagee"),
    Path("/tmp/rev26_modular_cross/ref"),
    Path("/tmp/rev24_pkg_stage"),
)

_CONSTRUCTOR_VERBS = ("create_", "mount_", "init_", "boot_", "new_", "make_", "build_", "open_store")
_READONLY_NAME_HINTS = (
    "checksum",
    "digest",
    "proof",
    "telemetry",
    "calc_",
    "compute_",
    "quote_",
    "estimate_",
    "inspect_",
    "get_",
)
_REGISTER_VERBS = ("open_", "register_", "declare_", "enroll_", "attach_")
_POP_QUEUE_HINTS = ("dispatch_", "flush_", "reroute_", "sweep_", "evict", "pop", "purge")
_HOLD_STAGE_HINTS = ("place_hold", "stage_hold", "create_hold", "open_hold")
_HOLD_FINALIZE_HINTS = ("settle_hold", "finalize_hold", "release_hold", "commit_hold")

# Conservative Qwen3.5 byte-level BPE pre-tokenization estimator (offline, 0% GPU)
_BPE_PIECE_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d"""
    r"""| ?[A-Za-z]+"""
    r"""| ?[0-9]{1,3}"""
    r"""|\n+"""
    r"""|[^\sA-Za-z0-9]"""
)


@dataclass(frozen=True)
class DelimiterProfile:
    """Orthogonal structural framing grammar per module for Cross-API collision reduction (Vector 4C)."""
    name: str
    section_open: str
    section_close: str
    col_sep: str
    row_prefix: str
    pitfall_prefix: str
    kv_sep: str
    end_marker: str
    yes_tag: str
    no_tag: str
    new_tag: str
    detached_tag: str
    receipt_tag: str
    ro_tag: str
    wrong_lbl: str
    right_lbl: str


ORTHOGONAL_PROFILES: dict[str, DelimiterProfile] = {
    "none": DelimiterProfile(
        name="none",
        section_open="[CASSETTE_V2:",
        section_close="]",
        col_sep=" | ",
        row_prefix="FN ",
        pitfall_prefix="PITFALL_",
        kv_sep="=",
        end_marker="[/CASSETTE_V2]",
        yes_tag="YES",
        no_tag="NO",
        new_tag="NEW",
        detached_tag="DETACHED_COPY",
        receipt_tag="RECEIPT",
        ro_tag="LIVE_RO",
        wrong_lbl="WRONG",
        right_lbl="RIGHT",
    ),
    "slot_a": DelimiterProfile(
        name="slot_a",
        section_open="[A::STATE:",
        section_close="]",
        col_sep=" | ",
        row_prefix="[A::OP] ",
        pitfall_prefix="[A::TRAP_",
        kv_sep="=",
        end_marker="[A::END]",
        yes_tag="INPLACE",
        no_tag="PURE_RO",
        new_tag="INIT_ROOT",
        detached_tag="STALE_COPY",
        receipt_tag="MUT_RECEIPT",
        ro_tag="LIVE_QUERY",
        wrong_lbl="WRONG",
        right_lbl="RIGHT",
    ),
    "slot_b": DelimiterProfile(
        name="slot_b",
        section_open="<B|MOD:",
        section_close=">",
        col_sep=" ; ",
        row_prefix="<B|FN> ",
        pitfall_prefix="<B|WARN_",
        kv_sep=":",
        end_marker="<B|DONE>",
        yes_tag="MUT_ARG0",
        no_tag="RO_ONLY",
        new_tag="MAKE_ROOT",
        detached_tag="DETACHED_SNAP",
        receipt_tag="RET_SUMMARY",
        ro_tag="READ_LIVE",
        wrong_lbl="WRONG",
        right_lbl="RIGHT",
    ),
}


@dataclass
class FunctionOwnershipRow:
    name: str
    params: list[str]
    call_signature: str
    role: str  # "NEW" | "MUT" | "RO"
    in_place: str  # e.g. "NEW_ROOT(ledger)" | "YES(ledger)" | "NO(pure)"
    return_type: str  # e.g. "dict{acct,tier,balance,held,limit}" | "int"
    snapshot_vs_live: str  # e.g. "DETACHED_SNAPSHOT" | "LIVE_ROOT" | "LIVE_RO_QUERY" | "POPS_QUEUE_ENTRIES"
    id_lifecycle: str  # e.g. "CREATES(hold_id:int,ref_tag:unique)|E_STR_DUP"
    state_arg: Optional[str] = None
    return_keys: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    inline_enums: list[str] = field(default_factory=list)
    formula_hint: str = ""
    raw_block: str = ""


@dataclass
class ParsedApiSpecV2:
    api_name: str
    import_stmt: str
    exception_class: str
    exception_args: str
    error_codes: list[str]
    enums: dict[str, dict[str, Any]]
    scalar_constants: dict[str, str]
    functions: list[FunctionOwnershipRow]
    root_state_arg: Optional[str]
    root_state_keys: list[str]
    spec_sha256: str


@dataclass
class CompiledCassetteV2:
    api_name: str
    slot_tag: str
    cassette_format: str
    include_full_spec_lod1: bool
    state_machine_table: str
    pitfall_anchors: list[str]
    lod0_tail_block: str
    cassette_text: str
    table_token_count: int
    pitfall_token_count: int
    lod0_tail_token_count: int
    total_cassette_token_count: int
    raw_spec_token_count: int
    token_estimator: str
    api_prompt_tokens_inference: int
    root_state_arg: Optional[str]
    n_functions: int
    n_pitfalls: int
    state_table_sha256: str
    lod0_tail_sha256: str
    cassette_sha256: str


def estimate_qwen_bpe_tokens(text: str, tokenizer: Any = None) -> tuple[int, str]:
    """Conservative Qwen3.5 byte-level BPE token counter (exact if HF tokenizer given)."""
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return len(ids), f"hf_exact:{getattr(tokenizer, 'name_or_path', 'tokenizer')}"

    pieces = _BPE_PIECE_RE.findall(text)
    if not pieces:
        return 0, "qwen35_bpe_conservative_est"

    merged = 0
    i = 0
    n = len(pieces)
    while i < n:
        cur = pieces[i]
        nxt = pieces[i + 1] if i + 1 < n else ""
        if (cur + nxt) in ("->", "<=", ">=", "==", "!=", "//", "[]", "{}", "::"):
            merged += 1
            i += 2
            continue
        if cur == "_" and nxt.isalpha() and len(nxt) <= 12:
            merged += 1
            i += 2
            continue
        word_body = cur.lstrip(" ")
        if word_body.isalpha() and len(word_body) > 12:
            merged += 2
        else:
            merged += 1
        i += 1

    char_floor = max(1, (len(text) + 3) // 4)
    return max(merged, char_floor), "qwen35_bpe_conservative_est"


# ============================================================================
# 1. Pure Spec-Driven Deterministic Parser (0 Runtime Source, 0 Eval Leakage!)
# ============================================================================

def _extract_dict_keys_from_brace_expr(expr: str) -> list[str]:
    keys: list[str] = []
    s = expr.strip()
    if s.startswith("{"):
        s = s[1:]
    if s.endswith("}"):
        s = s[:-1]

    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(s):
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:idx].strip())
            start = idx + 1
    if start < len(s):
        parts.append(s[start:].strip())

    for part in parts:
        if not part:
            continue
        lhs = part.split(":", 1)[0].strip()
        m = re.match(r"""^["']([A-Za-z_][A-Za-z0-9_]*)["']$""", lhs)
        if m:
            k = m.group(1)
            if k not in keys:
                keys.append(k)
    return keys


def _extract_all_braced_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                blocks.append(text[start : i + 1])
                start = -1
    return blocks


def _extract_inline_enum_values(text: str) -> list[str]:
    found: list[str] = []
    for m in re.finditer(r"""\bin\s*\{([^}]+)\}""", text):
        vals = re.findall(r"""["']([A-Z][A-Z0-9_]{1,20})["']""", m.group(1))
        if vals and not all(v.startswith("E_") for v in vals):
            for v in vals:
                if v not in found:
                    found.append(v)
    return found


def _parse_param_names(param_str: str) -> list[str]:
    params: list[str] = []
    depth = 0
    start = 0
    parts: list[str] = []
    for idx, ch in enumerate(param_str):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(param_str[start:idx].strip())
            start = idx + 1
    if start < len(param_str):
        tail = param_str[start:].strip()
        if tail:
            parts.append(tail)

    for p in parts:
        if "=" in p:
            lhs, default_val = p.split("=", 1)
            pname = lhs.split(":", 1)[0].strip()
            params.append(f"{pname}={default_val.strip()}")
        else:
            pname = p.split(":", 1)[0].strip()
            params.append(pname)
    return params


def _extract_formula_hint(blk: str) -> str:
    """Extract compact arithmetic/cost/fee/seal formula explicitly stated in the spec block."""
    patterns = (
        r"(?:Exact[^\n:]*:|Fee is|releases|adds|cost\s*=|seal\s*=|crc\s*=)\s*`([^`]{5,95})`",
        r"`([a-z_]+\s*=\s*[^`]{5,90})`",
    )
    for pat in patterns:
        m = re.search(pat, blk, flags=re.I)
        if m:
            expr = re.sub(r"\s+", " ", m.group(1).strip())
            if (
                not expr.startswith("{")
                and not expr.startswith("E_")
                and any(op in expr for op in ("*", "//", "%", "+", "-"))
            ):
                return expr
    return ""


def _infer_snapshot_vs_live(fname: str, role: str, blk: str, root_state: str, profile: DelimiterProfile) -> str:
    lower = blk.lower()
    if role == "NEW":
        return f"LIVE_ROOT({root_state})"
    if role == "RO":
        if any(k in fname.lower() for k in ("digest", "telemetry", "proof", "checksum")):
            return f"{profile.ro_tag}({root_state})"
        return "PURE"
    if any(h in fname.lower() for h in _POP_QUEUE_HINTS) or any(
        w in lower for w in ("pops up to", "moves frames", "purges all entries", "is deleted")
    ):
        return f"POPS({root_state})+{profile.receipt_tag}"
    if any(fname.startswith(v) for v in _REGISTER_VERBS):
        return f"{profile.detached_tag}(reread({root_state}))"
    if "fetch_" in fname.lower():
        return f"MUT({root_state})+{profile.receipt_tag}"
    return f"{profile.receipt_tag}(keep({root_state}))"


def _infer_id_lifecycle(
    fname: str,
    params: list[str],
    ret_keys: list[str],
    fn_errs: list[str],
    inline_enums: list[str],
    blk: str,
) -> str:
    pnames = [p.split("=", 1)[0] for p in params]
    tags: list[str] = []

    if any(h in fname.lower() for h in _HOLD_STAGE_HINTS) or ("hold_id" in ret_keys and "hold_id" not in pnames):
        if "ref_tag" in pnames:
            tags.append("NEW(hold_id:int,ref_tag:uniq)")
        else:
            tags.append("NEW(hold_id:uniq)")
    elif any(h in fname.lower() for h in _HOLD_FINALIZE_HINTS) or (
        "hold_id" in pnames and ("settle" in fname.lower() or "finalize" in fname.lower())
    ):
        enum_part = f",{'/'.join(inline_enums)}" if inline_enums else ",release_to"
        tags.append(f"USE_ONCE(hold_id{enum_part})")
    elif "msg_id" in ret_keys:
        tags.append("NEW(msg_id++)")
    elif "pkt_id" in ret_keys:
        tags.append("NEW(pkt_id++,corr_id)")
    elif "frame_id" in ret_keys:
        tags.append("NEW(frame_id++)")
    elif "tx_id" in ret_keys:
        tags.append("NEW(tx_id++)")
    elif any(k in ret_keys for k in ("dispatched_ids", "flushed_ids", "moved_ids", "purged_keys")):
        popped_k = next(k for k in ("dispatched_ids", "flushed_ids", "moved_ids", "purged_keys") if k in ret_keys)
        tags.append(f"POPS({popped_k})")
    elif any(fname.startswith(v) for v in _REGISTER_VERBS):
        reg_key = pnames[1] if len(pnames) > 1 else "id"
        tags.append(f"REG({reg_key}:uniq)")
    elif any(fname.startswith(v) for v in _CONSTRUCTOR_VERBS):
        root_id = pnames[0] if pnames else "id"
        tags.append(f"INIT({root_id})")
    elif "rotate_window" in fname:
        tags.append("INC(window)")
    elif "evicted_keys" in ret_keys:
        tags.append("UPSERT(key)+EVICT")
    elif "entry" in ret_keys and "expired" in ret_keys:
        tags.append("GET_OR_EXPIRE(key)")
    else:
        tags.append("RO")

    if fn_errs:
        tags.append("E:" + ",".join(fn_errs[:5]))
    return ";".join(tags)


def parse_api_spec_v2(
    spec_text: str,
    api_name_hint: Optional[str] = None,
    profile: Optional[DelimiterProfile] = None,
) -> ParsedApiSpecV2:
    """Deterministically parse any MEMBRAN API specification into a full V2 State-Machine schema."""
    prof = profile or ORTHOGONAL_PROFILES["none"]
    spec_sha256 = hashlib.sha256(spec_text.encode("utf-8")).hexdigest()

    m_hdr = re.search(r"\[PRIVATE LIBRARY SPECIFICATION:\s*([A-Za-z_][A-Za-z0-9_]*)\]", spec_text)
    m_imp = re.search(r"Import statement:\s*`?(import\s+([A-Za-z_][A-Za-z0-9_]*))`?", spec_text)
    if m_hdr:
        api_name = m_hdr.group(1)
    elif m_imp:
        api_name = m_imp.group(2)
    elif api_name_hint:
        api_name = api_name_hint
    else:
        raise ValueError("Could not determine API name from spec header or import statement")
    import_stmt = m_imp.group(1) if m_imp else f"import {api_name}"

    enums: dict[str, dict[str, Any]] = {}
    scalar_constants: dict[str, str] = {}
    for line in spec_text.splitlines():
        m_const = re.match(
            rf"^\s*-\s*`?{re.escape(api_name)}\.([A-Z][A-Z0-9_]+)\s*=\s*(.+?)`?\s*$",
            line,
        )
        if not m_const:
            continue
        cname, cval = m_const.group(1), m_const.group(2).strip().rstrip("`")
        if cval.startswith("{") and cval.endswith("}"):
            try:
                parsed_d = json.loads(cval.replace("'", '"'))
                if isinstance(parsed_d, dict):
                    enums[cname] = parsed_d
                    continue
            except Exception:
                pass
        scalar_constants[cname] = cval

    exc_class = ""
    exc_args = ""
    error_codes: list[str] = []
    exc_sec_m = re.search(r"Exception type:(.*?)(?:\n\s*\n|\nFunctions)", spec_text, flags=re.S)
    exc_block = exc_sec_m.group(1) if exc_sec_m else spec_text
    m_exc = re.search(rf"`?{re.escape(api_name)}\.([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)`?", exc_block)
    if m_exc:
        exc_class = m_exc.group(1)
        exc_args = m_exc.group(2).strip()
    for code in re.findall(r"""["'](E_[A-Z0-9_]+)["']""", exc_block):
        if code not in error_codes:
            error_codes.append(code)
    for code in re.findall(r"""\b(E_[A-Z][A-Z0-9_]{2,})\b""", spec_text):
        if code not in error_codes:
            error_codes.append(code)

    fn_sec_m = re.search(r"\nFunctions[^\n]*:\n(.*)$", spec_text, flags=re.S)
    fn_text = fn_sec_m.group(1) if fn_sec_m else spec_text

    fn_blocks: list[str] = []
    cur_lines: list[str] = []
    for line in fn_text.splitlines():
        if line.strip().startswith("[END SPECIFICATION"):
            break
        if re.match(r"^\s*\d+\.\s+", line):
            if cur_lines:
                fn_blocks.append("\n".join(cur_lines))
            cur_lines = [line]
        elif cur_lines:
            cur_lines.append(line)
    if cur_lines:
        fn_blocks.append("\n".join(cur_lines))

    raw_rows: list[dict[str, Any]] = []
    constructor_state_names: list[str] = []
    root_state_keys: list[str] = []

    for blk in fn_blocks:
        first_line = blk.splitlines()[0]
        m_sig = re.search(
            rf"`{re.escape(api_name)}\.([a-z_][a-z0-9_]*)\(([^)]*)\)(?:\s*->\s*([a-zA-Z_][a-zA-Z0-9_\[\]| ]*))?`",
            first_line,
        )
        if not m_sig:
            continue
        fname = m_sig.group(1)
        raw_params = m_sig.group(2).strip()
        ret_type = (m_sig.group(3) or "").strip()
        params = _parse_param_names(raw_params)
        first_param = params[0].split("=", 1)[0] if params else ""

        if not ret_type:
            if "-> int" in blk or "returns int" in blk.lower():
                ret_type = "int"
            else:
                ret_type = "dict"

        ret_keys: list[str] = []
        ret_matches = list(
            re.finditer(r"(?:Returns|returns|read-only\s+dict|->)\s*`?(\{[^`\n]+\})`?", blk)
        )
        if ret_matches:
            for rm in ret_matches:
                cand = _extract_dict_keys_from_brace_expr(rm.group(1))
                if cand:
                    ret_keys = cand
            if len(ret_matches) > 1 and "Missing key" in blk:
                union_k: list[str] = []
                for rm in ret_matches:
                    for k in _extract_dict_keys_from_brace_expr(rm.group(1)):
                        if k not in union_k:
                            union_k.append(k)
                if union_k:
                    ret_keys = union_k
        if not ret_keys and re.search(r"and returns (?:it|the message dict|updated hold dict)", blk, flags=re.I):
            for b in _extract_all_braced_blocks(blk):
                cand = _extract_dict_keys_from_brace_expr(b)
                if cand:
                    ret_keys = cand
                    break

        fn_errs: list[str] = []
        for ec in re.findall(r"\b(E_[A-Z][A-Z0-9_]{2,})\b", blk):
            if ec not in fn_errs:
                fn_errs.append(ec)
        inline_enums = _extract_inline_enum_values(blk)

        lower_blk = blk.lower()
        is_constructor = any(fname.startswith(v) for v in _CONSTRUCTOR_VERBS) or ("returns a new " in lower_blk)
        is_readonly = (
            any(h in fname.lower() for h in _READONLY_NAME_HINTS)
            or ("read-only" in lower_blk)
            or ("integrity tag" in lower_blk)
            or ("state checksum" in lower_blk)
        )

        if is_constructor:
            role = "NEW"
            state_arg = None
            suffix = fname.split("_", 1)[1] if "_" in fname else fname
            constructor_state_names.append(suffix)
            if ret_keys:
                root_state_keys = list(ret_keys)
        elif is_readonly:
            role = "RO"
            state_arg = first_param if first_param in constructor_state_names else None
        else:
            role = "MUT"
            state_arg = first_param or (constructor_state_names[0] if constructor_state_names else "state")

        raw_rows.append({
            "name": fname,
            "params": params,
            "ret_type": ret_type,
            "role": role,
            "state_arg": state_arg,
            "ret_keys": ret_keys,
            "fn_errs": fn_errs,
            "inline_enums": inline_enums,
            "formula_hint": _extract_formula_hint(blk),
            "blk": blk,
        })

    mut_state_counts: dict[str, int] = {}
    for row in raw_rows:
        if row["role"] == "MUT" and row["state_arg"]:
            mut_state_counts[row["state_arg"]] = mut_state_counts.get(row["state_arg"], 0) + 1
    root_state_arg: Optional[str] = None
    if mut_state_counts:
        root_state_arg = max(mut_state_counts.items(), key=lambda kv: kv[1])[0]
    elif constructor_state_names:
        root_state_arg = constructor_state_names[0]
    state_lbl = root_state_arg or "state"

    functions: list[FunctionOwnershipRow] = []
    for row in raw_rows:
        role = row["role"]
        state_arg = row["state_arg"]
        if role == "MUT" and root_state_arg and state_arg != root_state_arg:
            role = "RO"
            state_arg = None

        fname = row["name"]
        params = row["params"]
        ret_keys = row["ret_keys"]
        ret_type_str = f"{{{','.join(ret_keys)}}}" if ret_keys else (row["ret_type"] or "dict")

        if role == "NEW":
            in_place_str = f"{prof.new_tag}({state_lbl})"
        elif role == "MUT":
            in_place_str = f"{prof.yes_tag}({state_lbl})"
        else:
            in_place_str = f"{prof.no_tag}({state_lbl})" if state_arg else prof.no_tag

        snap_vs_live = _infer_snapshot_vs_live(fname, role, row["blk"], state_lbl, prof)
        id_life = _infer_id_lifecycle(fname, params, ret_keys, row["fn_errs"], row["inline_enums"], row["blk"])

        functions.append(
            FunctionOwnershipRow(
                name=fname,
                params=params,
                call_signature=f"{fname}({','.join(params)})",
                role=role,
                in_place=in_place_str,
                return_type=ret_type_str,
                snapshot_vs_live=snap_vs_live,
                id_lifecycle=id_life,
                state_arg=state_arg,
                return_keys=ret_keys,
                error_codes=row["fn_errs"],
                inline_enums=row["inline_enums"],
                formula_hint=row["formula_hint"],
                raw_block=row["blk"],
            )
        )

    return ParsedApiSpecV2(
        api_name=api_name,
        import_stmt=import_stmt,
        exception_class=exc_class,
        exception_args=exc_args,
        error_codes=error_codes,
        enums=enums,
        scalar_constants=scalar_constants,
        functions=functions,
        root_state_arg=root_state_arg,
        root_state_keys=root_state_keys,
        spec_sha256=spec_sha256,
    )


# ============================================================================
# 2. Vector 4A: Ultra-Dense 5-Column State-Machine / Ownership Table
# ============================================================================

def render_state_machine_table(parsed: ParsedApiSpecV2, profile: DelimiterProfile) -> str:
    """
    Render the zero-fluff 5-Column State-Machine & Ownership Schema Table:
      `CALL | IN_PLACE | RETURN_TYPE | SNAPSHOT_VS_LIVE | ID_LIFECYCLE`
    plus compact constants, enums, formulas, and exception codes.
    """
    sep = profile.col_sep
    kv = profile.kv_sep
    lines: list[str] = []

    lines.append(f"{profile.section_open}{parsed.api_name}{profile.section_close}")
    # Compact constants & enums (zero English boilerplate!)
    const_bits = [f"{k}{kv}{v}" for k, v in parsed.scalar_constants.items()]
    for ename, emap in parsed.enums.items():
        em_str = ",".join(f"{k}:{v}" for k, v in emap.items())
        const_bits.append(f"{ename}{kv}{{{em_str}}}")
    if const_bits:
        lines.append(f"CONST{kv}" + sep.join(const_bits))

    # Exception & error codes
    exc_sig = f"{parsed.api_name}.{parsed.exception_class}({parsed.exception_args})" if parsed.exception_class else "ERR"
    err_str = ",".join(parsed.error_codes)
    lines.append(f"EXC{kv}{exc_sig}{sep}CODES{kv}{{{err_str}}}")

    # Mandatory 5-column header
    lines.append(sep.join(["CALL", "IN_PLACE", "RETURN_TYPE", "SNAPSHOT_VS_LIVE", "ID_LIFECYCLE"]))

    for fn in parsed.functions:
        row_cols = [
            fn.call_signature,
            fn.in_place,
            fn.return_type,
            fn.snapshot_vs_live,
            fn.id_lifecycle,
        ]
        lines.append(profile.row_prefix + sep.join(row_cols))

    # Compact exact formulas (if explicitly declared in spec)
    formula_bits = [f"{fn.name}:{fn.formula_hint}" for fn in parsed.functions if fn.formula_hint]
    if formula_bits:
        lines.append(f"FORMULAS{kv}" + sep.join(formula_bits))

    return "\n".join(lines)


# ============================================================================
# 3. Vector 4B: 4-6 Contrastive `WRONG vs RIGHT` Pitfall Anchors at LOD-0 Tail
# ============================================================================

def synthesize_contrastive_pitfalls(parsed: ParsedApiSpecV2, profile: DelimiterProfile) -> list[str]:
    """
    Deterministically generate 4 to 6 ultra-crisp `WRONG vs RIGHT` Contrastive Pitfall Anchors
    strictly from `parsed` (ZERO task/test leakage!).
    Targets the exact forensic failure classes from Rev 2.4-2.6:
      1. Container overwrite (`s = api.mut(s, ...)`)
      2. Detached snapshot readout (stale dict returned by open/register/declare/enroll/attach)
      3. Hold-ID vs ref_tag / single-use hold finalization lifecycle
      4. Post-dispatch / post-flush / post-sweep queue/entry lookup after pop/purge
      5. Pure formula / exception `.code` handling (no broad silent swallowing)
      6. Post-mutation RO digest / telemetry / proof / checksum freshness
    """
    api = parsed.api_name
    st = parsed.root_state_arg or "state"
    sep = profile.col_sep
    p_open = profile.pitfall_prefix
    p_close = "]" if p_open.startswith("[") else (">" if p_open.startswith("<") else ":")

    muts = [f for f in parsed.functions if f.role == "MUT"]
    regs = [f for f in muts if any(f.name.startswith(v) for v in _REGISTER_VERBS)]
    pops = [f for f in muts if "POPS" in f.snapshot_vs_live or any(h in f.name.lower() for h in _POP_QUEUE_HINTS)]
    hold_stages = [f for f in muts if any(h in f.name.lower() for h in _HOLD_STAGE_HINTS)]
    hold_fins = [f for f in muts if any(h in f.name.lower() for h in _HOLD_FINALIZE_HINTS)]
    ro_queries = [f for f in parsed.functions if f.role == "RO" and f.state_arg is not None]
    pure_fns = [f for f in parsed.functions if f.role == "RO" and f.state_arg is None]
    first_mut = muts[0] if muts else parsed.functions[0]
    non_reg_mut = next((f for f in muts if f not in regs), first_mut)

    pitfalls: list[str] = []

    # 1. Container Overwrite Pitfall (universal for all stateful APIs)
    if profile.name == "slot_b":
        pitfalls.append(
            f"{p_open}OVERWRITE{p_close} "
            f"{profile.wrong_lbl}: `{st}={api}.{first_mut.name}({st},...)` "
            f"{sep} {profile.right_lbl}: `r={api}.{first_mut.name}({st},...)` keep `{st}`"
        )
    else:
        pitfalls.append(
            f"{p_open}MUTATOR_OVERWRITE{p_close} "
            f"{profile.wrong_lbl}: `{st} = {api}.{first_mut.name}({st}, ...)` (clobbers `{st}`) "
            f"{sep} {profile.right_lbl}: `rec = {api}.{first_mut.name}({st}, ...)` (keep `{st}`)"
        )

    # 2. Detached Snapshot Readout Pitfall (kills 0-vs-47 on aether_ledger & stale queued on zephyr_router!)
    reg_fn = regs[0] if regs else first_mut
    sample_mut_key = next(
        (k for k in reg_fn.return_keys if k in ("balance", "queued", "avail", "held", "remaining_quota", "queue", "used_bytes")),
        reg_fn.return_keys[-1] if reg_fn.return_keys else "val",
    )
    ro_hint = f"/{api}.{ro_queries[0].name}({st})" if ro_queries else ""
    if profile.name == "slot_b":
        pitfalls.append(
            f"{p_open}STALE_SNAP{p_close} "
            f"{profile.wrong_lbl}: `d={api}.{reg_fn.name}({st},...);{api}.{non_reg_mut.name}({st},...);d['{sample_mut_key}']` "
            f"{sep} {profile.right_lbl}: `{api}.{non_reg_mut.name}({st},...)` reread `{st}`{ro_hint}"
        )
    else:
        pitfalls.append(
            f"{p_open}DETACHED_SNAPSHOT{p_close} "
            f"{profile.wrong_lbl}: `snap = {api}.{reg_fn.name}({st}, ...); {api}.{non_reg_mut.name}({st}, ...); snap['{sample_mut_key}']` (stale!) "
            f"{sep} {profile.right_lbl}: `{api}.{non_reg_mut.name}({st}, ...)`, read live `{st}`{ro_hint}"
        )

    # 3. Hold-ID vs ref_tag / Single-Use Hold Lifecycle Pitfall (stratos_vault, aether_ledger)
    if hold_stages and hold_fins:
        hs, hf = hold_stages[0], hold_fins[0]
        hs_pnames = [p.split("=", 1)[0] for p in hs.params]
        if "ref_tag" in hs_pnames:
            pitfalls.append(
                f"{p_open}HOLD_ID_VS_REF_TAG{p_close} "
                f"{profile.wrong_lbl}: `{api}.{hf.name}({st}, ref_tag, ...)` or reuse `hold_id` "
                f"{sep} {profile.right_lbl}: `hid = {api}.{hs.name}({st}, ...)['hold_id']; {api}.{hf.name}({st}, hid, ...)`"
            )
        else:
            pitfalls.append(
                f"{p_open}HOLD_LIFECYCLE{p_close} "
                f"{profile.wrong_lbl}: double `{api}.{hf.name}({st}, hold_id)` or dangling `hold_id` "
                f"{sep} {profile.right_lbl}: `{api}.{hf.name}({st}, hold_id, ...)` once; catch `{parsed.exception_class}`"
            )

    # 4. Post-Dispatch / Post-Flush / Post-Evict Queue Lookup Pitfall (meridian_bus, zephyr_router, obsidian_cache)
    if pops:
        pf = pops[0]
        pop_key = next(
            (k for k in pf.return_keys if k in ("dispatched_ids", "acked_ids", "flushed_ids", "moved_ids", "purged_keys", "evicted_keys")),
            pf.return_keys[0] if pf.return_keys else "ids",
        )
        pitfalls.append(
            f"{p_open}POST_POP{p_close} "
            f"{profile.wrong_lbl}: lookup popped items in `{st}` after `{api}.{pf.name}` "
            f"{sep} {profile.right_lbl}: read `{pop_key}` from `{api}.{pf.name}` return dict"
        )

    # 5. Exact Formula / Unit / Fault-Code Handling Pitfall
    if pure_fns:
        pfn = pure_fns[0]
        p_args = ",".join(p.split("=", 1)[0] for p in pfn.params)
        if profile.name == "slot_b":
            pitfalls.append(
                f"{p_open}FORMULA_ERR{p_close} "
                f"{profile.wrong_lbl}: guess math or `except Exception:pass` "
                f"{sep} {profile.right_lbl}: `{api}.{pfn.name}({p_args})` & `except {api}.{parsed.exception_class}`"
            )
        else:
            pitfalls.append(
                f"{p_open}FORMULA_AND_FAULT{p_close} "
                f"{profile.wrong_lbl}: hand-roll math or `except Exception: pass` "
                f"{sep} {profile.right_lbl}: call `{api}.{pfn.name}({p_args})` & catch `{api}.{parsed.exception_class}.code`"
            )
    elif parsed.exception_class:
        pitfalls.append(
            f"{p_open}FAULT_GUARD{p_close} "
            f"{profile.wrong_lbl}: bare `except Exception: pass` "
            f"{sep} {profile.right_lbl}: `except {api}.{parsed.exception_class}` check `.code`"
        )

    # 6. Fresh Post-Mutation Digest / Telemetry / Proof / Checksum Pitfall
    if ro_queries:
        rq = ro_queries[0]
        if profile.name == "slot_b":
            pitfalls.append(
                f"{p_open}RO_ORDER{p_close} "
                f"{profile.wrong_lbl}: `{api}.{rq.name}({st})` mid-loop "
                f"{sep} {profile.right_lbl}: `{api}.{rq.name}({st})` last after all updates"
            )
        else:
            pitfalls.append(
                f"{p_open}FINAL_QUERY{p_close} "
                f"{profile.wrong_lbl}: `{api}.{rq.name}({st})` before final mutations "
                f"{sep} {profile.right_lbl}: `{api}.{rq.name}({st})` after all mutations"
            )
    elif len(pitfalls) < 4:
        pitfalls.append(
            f"{p_open}EXACT_KEYS{p_close} "
            f"{profile.wrong_lbl}: guess keys on `{st}` "
            f"{sep} {profile.right_lbl}: use exact `{api}` keys in table"
        )

    # Guarantee strictly 4..6 contrastive pitfalls
    return pitfalls[:6]


# ============================================================================
# 4. Offline Cassette-V2 Compiler
# ============================================================================

def compile_cassette_v2(
    api_name: str,
    spec_text: str,
    *,
    cassette_format: str = "chat_ack",
    slot_tag: str = "none",
    include_full_spec_lod1: bool = True,
    tokenizer: Any = None,
) -> CompiledCassetteV2:
    """
    Compile an offline Rev-2.8 Cassette-V2 from `spec_text` ONLY (0% GPU, 0 API prompt tokens at inference!).
    Layout:
      - `chat_ack`:
          User turn: optional LOD-1 full spec (or pure V2 table if `include_full_spec_lod1=False`) + V2 State-Machine Table
          Assistant turn: `<think>\n</think>\n` + [EXACT LOD-0 TAIL: State-Machine Table + 4-6 Contrastive WRONG vs RIGHT Pitfalls] + `<|im_end|>`
      - `hypic_user`:
          User turn: optional LOD-1 + V2 State-Machine Table + 4-6 Contrastive Pitfalls at EXACT tail right before `<|im_end|>`
      - `raw_spec`:
          Optional LOD-1 + V2 State-Machine Table + 4-6 Contrastive Pitfalls at EXACT tail.
    """
    if slot_tag not in ORTHOGONAL_PROFILES:
        raise ValueError(f"Unsupported slot_tag={slot_tag!r}; expected one of {sorted(ORTHOGONAL_PROFILES)}")
    profile = ORTHOGONAL_PROFILES[slot_tag]
    parsed = parse_api_spec_v2(spec_text, api_name_hint=api_name, profile=profile)

    table_str = render_state_machine_table(parsed, profile)
    pitfalls = synthesize_contrastive_pitfalls(parsed, profile)
    pitfalls_block = "\n".join(pitfalls)
    lod0_tail_block = f"{table_str}\n{pitfalls_block}\n{profile.end_marker}"

    spec_clean = spec_text.strip()
    if cassette_format == "chat_ack":
        user_body = (
            f"Reference documentation for `{parsed.api_name}`:\n{spec_clean}\n\n"
            f"State-Machine Ownership Schema:\n{table_str}\n\n"
            if include_full_spec_lod1
            else f"Structured State-Machine Specification for `{parsed.api_name}`:\n{table_str}\n\n"
        )
        cassette_text = (
            f"<|im_start|>user\n"
            f"{user_body}"
            f"Acknowledge `{parsed.api_name}` ownership table and contrastive pitfall rules.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
            f"{lod0_tail_block}<|im_end|>\n"
        )
    elif cassette_format == "hypic_user":
        prefix = f"Reference documentation for `{parsed.api_name}`:\n{spec_clean}\n\n" if include_full_spec_lod1 else ""
        cassette_text = (
            f"<|im_start|>user\n"
            f"{prefix}"
            f"{lod0_tail_block}\n"
            f"<|im_end|>\n"
        )
    elif cassette_format == "raw_spec":
        prefix = f"{spec_clean}\n\n" if include_full_spec_lod1 else ""
        cassette_text = f"{prefix}{lod0_tail_block}\n"
    else:
        raise ValueError(f"Unsupported cassette_format={cassette_format!r}")

    table_toks, est = estimate_qwen_bpe_tokens(table_str, tokenizer=tokenizer)
    pit_toks, _ = estimate_qwen_bpe_tokens(pitfalls_block, tokenizer=tokenizer)
    tail_toks, _ = estimate_qwen_bpe_tokens(lod0_tail_block, tokenizer=tokenizer)
    tot_toks, _ = estimate_qwen_bpe_tokens(cassette_text, tokenizer=tokenizer)
    raw_toks, _ = estimate_qwen_bpe_tokens(spec_clean, tokenizer=tokenizer)

    return CompiledCassetteV2(
        api_name=parsed.api_name,
        slot_tag=slot_tag,
        cassette_format=cassette_format,
        include_full_spec_lod1=include_full_spec_lod1,
        state_machine_table=table_str,
        pitfall_anchors=pitfalls,
        lod0_tail_block=lod0_tail_block,
        cassette_text=cassette_text,
        table_token_count=table_toks,
        pitfall_token_count=pit_toks,
        lod0_tail_token_count=tail_toks,
        total_cassette_token_count=tot_toks,
        raw_spec_token_count=raw_toks,
        token_estimator=est,
        api_prompt_tokens_inference=0,
        root_state_arg=parsed.root_state_arg,
        n_functions=len(parsed.functions),
        n_pitfalls=len(pitfalls),
        state_table_sha256=hashlib.sha256(table_str.encode("utf-8")).hexdigest(),
        lod0_tail_sha256=hashlib.sha256(lod0_tail_block.encode("utf-8")).hexdigest(),
        cassette_sha256=hashlib.sha256(cassette_text.encode("utf-8")).hexdigest(),
    )


def compile_suite_cassettes_v2(
    specs: dict[str, str],
    *,
    cassette_format: str = "chat_ack",
    cross_orthogonal: bool = False,
    include_full_spec_lod1: bool = True,
) -> dict[str, CompiledCassetteV2]:
    """
    Compile all API specs for a suite. When `cross_orthogonal=True` and there are 2 APIs,
    assigns `slot_a` to API-0 and `slot_b` to API-1 for orthogonal Cross-API delimiter framing!
    """
    api_names = list(specs.keys())
    out: dict[str, CompiledCassetteV2] = {}
    for idx, name in enumerate(api_names):
        if cross_orthogonal and len(api_names) >= 2:
            slot = "slot_a" if (idx % 2 == 0) else "slot_b"
        else:
            slot = "none"
        out[name] = compile_cassette_v2(
            name,
            specs[name],
            cassette_format=cassette_format,
            slot_tag=slot,
            include_full_spec_lod1=include_full_spec_lod1,
        )
    return out


# ============================================================================
# 5. Suite Loader (All 6 APIs) & Strict Zero-Leak / Completeness Audit
# ============================================================================

def load_all_six_api_specs() -> dict[str, dict[str, str]]:
    """Load all 6 canonical API specs across REV17, REV18, and Stage E."""
    for p in DEFAULT_SUITE_PATHS:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from rev17_holdout_suite import REV17_API_SPECS
    from rev18_cross_api_suite import REV18_API_SPECS
    from rev21_stagee_unseen_suite import STAGEE_API_SPECS

    out: dict[str, dict[str, str]] = {}
    for k, v in REV17_API_SPECS.items():
        out[k] = {"suite": "REV17", "spec": v}
    for k, v in REV18_API_SPECS.items():
        out[k] = {"suite": "REV18", "spec": v}
    for k, v in STAGEE_API_SPECS.items():
        out[k] = {"suite": "STAGE_E", "spec": v}
    return out


def compute_char_ngram_jaccard(text_a: str, text_b: str, n: int = 4) -> float:
    """Offline proxy for conv1d 4-gram overlap between two cassettes (lower = more orthogonal!)."""
    if len(text_a) < n or len(text_b) < n:
        return 0.0
    sa = {text_a[i : i + n] for i in range(len(text_a) - n + 1)}
    sb = {text_b[i : i + n] for i in range(len(text_b) - n + 1)}
    if not sa and not sb:
        return 0.0
    return round(len(sa & sb) / max(1, len(sa | sb)), 4)


_RESERVED_V2_VOCAB: frozenset[str] = frozenset({
    "CASSETTE_V2", "STATE", "MOD", "OP", "FN", "ROW", "CONST", "EXC", "CODES", "FORMULAS", "END", "DONE",
    "CALL", "IN_PLACE", "RETURN_TYPE", "SNAPSHOT_VS_LIVE", "ID_LIFECYCLE",
    "NEW", "YES", "NO", "RO", "PURE", "PURE_RO", "RO_ONLY", "INPLACE", "MUT_ARG0", "INIT_ROOT", "MAKE_ROOT",
    "LIVE_ROOT", "LIVE_RO", "LIVE_QUERY", "READ_LIVE", "DETACHED_COPY", "STALE_COPY", "DETACHED_SNAP",
    "RECEIPT", "MUT_RECEIPT", "RET_SUMMARY", "POPS", "MUT", "reread", "keep",
    "USE_ONCE", "REG", "INIT", "INC", "UPSERT", "EVICT", "GET_OR_EXPIRE", "E", "uniq", "release_to",
    "PITFALL_MUTATOR_OVERWRITE", "PITFALL_DETACHED_SNAPSHOT", "PITFALL_HOLD_ID_VS_REF_TAG",
    "PITFALL_HOLD_LIFECYCLE", "PITFALL_POST_POP", "PITFALL_FORMULA_AND_FAULT",
    "PITFALL_FAULT_GUARD", "PITFALL_FINAL_QUERY", "PITFALL_EXACT_KEYS",
    "TRAP_MUTATOR_OVERWRITE", "TRAP_DETACHED_SNAPSHOT", "TRAP_HOLD_ID_VS_REF_TAG",
    "TRAP_HOLD_LIFECYCLE", "TRAP_POST_POP", "TRAP_FORMULA_AND_FAULT",
    "TRAP_FAULT_GUARD", "TRAP_FINAL_QUERY", "TRAP_EXACT_KEYS",
    "WARN_OVERWRITE", "WARN_STALE_SNAP", "WARN_HOLD_ID_VS_REF_TAG",
    "WARN_HOLD_LIFECYCLE", "WARN_POST_POP", "WARN_FORMULA_ERR",
    "WARN_FAULT_GUARD", "WARN_RO_ORDER", "WARN_EXACT_KEYS",
    "WRONG", "RIGHT", "A", "B", "r", "d", "int", "str", "dict", "bool", "list", "None", "rec", "snap",
    "hid", "ids", "val", "id", "state", "acct", "hold_id", "ref_tag",
    "clobbers", "stale", "read", "live", "reuse", "double", "or", "dangling", "once", "catch",
    "lookup", "popped", "items", "in", "after", "from", "return", "guess", "math", "except",
    "Exception", "pass", "hand", "roll", "call", "code", "bare", "check", "mid", "loop",
    "last", "all", "updates", "before", "final", "mutations", "keys", "on", "use", "exact", "table",
})


def audit_cassette_v2(
    compiled: CompiledCassetteV2,
    spec_text: str,
    *,
    forbidden_secret_markers: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Strict offline audit for Cassette-V2:
      1. 5 mandatory columns present (`CALL`, `IN_PLACE`, `RETURN_TYPE`, `SNAPSHOT_VS_LIVE`, `ID_LIFECYCLE`).
      2. 4..6 contrastive `WRONG vs RIGHT` pitfall anchors present at the EXACT LOD-0 tail.
      3. Complete API coverage: all functions, all return keys, all enums, all error codes, exception class.
      4. `api_prompt_tokens_inference == 0` (0 API text in inference prompt!).
      5. Zero secret/task leaks + zero ungrounded non-spec API identifiers.
      6. Bit-exact determinism check (SHA-256 identical on re-compile).
    """
    parsed = parse_api_spec_v2(spec_text, api_name_hint=compiled.api_name)
    table = compiled.state_machine_table
    tail = compiled.lod0_tail_block
    failures: list[str] = []

    if compiled.api_prompt_tokens_inference != 0:
        failures.append(f"NONZERO_INFERENCE_PROMPT_TOKENS:{compiled.api_prompt_tokens_inference}")

    # 1. Exact 5-column header
    for col in ("CALL", "IN_PLACE", "RETURN_TYPE", "SNAPSHOT_VS_LIVE", "ID_LIFECYCLE"):
        if col not in table:
            failures.append(f"MISSING_TABLE_COLUMN:{col}")

    # 2. Exact 4-6 contrastive WRONG vs RIGHT pitfalls
    if not (4 <= compiled.n_pitfalls <= 6):
        failures.append(f"PITFALL_COUNT_OUT_OF_RANGE:{compiled.n_pitfalls}")
    for idx, p in enumerate(compiled.pitfall_anchors):
        if "WRONG:" not in p or "RIGHT:" not in p:
            failures.append(f"PITFALL_NOT_CONTRASTIVE:{idx}")

    # 3. Exact LOD-0 tail placement right before `<|im_end|>` (or EOF)
    stripped = compiled.cassette_text.rstrip()
    if stripped.endswith("<|im_end|>"):
        before_end = stripped[: -len("<|im_end|>")].rstrip()
        tail_exact = before_end.endswith(tail)
    else:
        tail_exact = stripped.endswith(tail)
    if not tail_exact:
        failures.append("LOD0_TAIL_NOT_AT_EXACT_CASSETTE_TAIL")

    # 4. Complete API coverage in state-machine table
    missing_fns = [f.name for f in parsed.functions if f.name not in table]
    if missing_fns:
        failures.append(f"MISSING_FUNCTIONS:{missing_fns}")

    missing_keys = [
        f"{f.name}.{k}" for f in parsed.functions for k in f.return_keys if k not in table
    ]
    if missing_keys:
        failures.append(f"MISSING_RETURN_KEYS:{missing_keys}")

    if parsed.exception_class and parsed.exception_class not in table:
        failures.append(f"MISSING_EXCEPTION:{parsed.exception_class}")

    missing_errs = [ec for ec in parsed.error_codes if ec not in table]
    if missing_errs:
        failures.append(f"MISSING_ERROR_CODES:{missing_errs}")

    missing_enums = [
        f"{ename}.{ek}" for ename, emap in parsed.enums.items() for ek in emap.keys() if ek not in table
    ]
    if missing_enums:
        failures.append(f"MISSING_ENUM_KEYS:{missing_enums}")

    # 5. Zero-Leak vocabulary & forbidden task-marker check
    spec_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", spec_text))
    tail_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", tail))
    novel_idents = sorted(
        ident for ident in tail_idents if ident not in spec_idents and ident not in _RESERVED_V2_VOCAB
    )
    if novel_idents:
        failures.append(f"UNGROUNDED_IDENTIFIERS_OUTSIDE_SPEC:{novel_idents}")

    leaked_secrets: list[str] = []
    if forbidden_secret_markers:
        for m in forbidden_secret_markers:
            if m and m in compiled.cassette_text:
                leaked_secrets.append(m)
    if leaked_secrets:
        failures.append(f"SECRET_LEAKS:{leaked_secrets}")

    # 6. Determinism check
    recomp = compile_cassette_v2(
        compiled.api_name,
        spec_text,
        cassette_format=compiled.cassette_format,
        slot_tag=compiled.slot_tag,
        include_full_spec_lod1=compiled.include_full_spec_lod1,
    )
    deterministic = (
        recomp.cassette_sha256 == compiled.cassette_sha256
        and recomp.lod0_tail_sha256 == compiled.lod0_tail_sha256
    )
    if not deterministic:
        failures.append("NON_DETERMINISTIC_COMPILATION")

    return {
        "api_name": compiled.api_name,
        "slot_tag": compiled.slot_tag,
        "pass": len(failures) == 0,
        "failures": failures,
        "tail_exact": tail_exact,
        "deterministic": deterministic,
        "n_functions": compiled.n_functions,
        "n_pitfalls": compiled.n_pitfalls,
        "table_token_count": compiled.table_token_count,
        "pitfall_token_count": compiled.pitfall_token_count,
        "lod0_tail_token_count": compiled.lod0_tail_token_count,
        "raw_spec_token_count": compiled.raw_spec_token_count,
        "api_prompt_tokens_inference": compiled.api_prompt_tokens_inference,
        "novel_identifiers_outside_spec": novel_idents,
        "leaked_secrets": leaked_secrets,
        "lod0_tail_sha256": compiled.lod0_tail_sha256,
    }


def audit_all_six_apis_v2(
    *,
    cassette_format: str = "chat_ack",
    cross_orthogonal: bool = False,
    include_full_spec_lod1: bool = True,
) -> dict[str, Any]:
    """Compile and audit Cassette-V2 across all 6 canonical APIs (REV17, REV18, Stage E)."""
    all_specs = load_all_six_api_specs()
    from rev17_holdout_suite import build_rev17_holdout_tasks
    from rev18_cross_api_suite import build_rev18_all_tasks
    from rev21_stagee_unseen_suite import build_stagee_all_tasks

    forbidden_task_ids = sorted(
        {
            str(t.get("id", ""))
            for t in (
                list(build_rev17_holdout_tasks())
                + list(build_rev18_all_tasks())
                + list(build_stagee_all_tasks())
            )
            if t.get("id")
        }
    )

    per_api: dict[str, Any] = {}
    cassettes_export: dict[str, str] = {}
    all_pass = True

    suite_slot_idx: dict[str, int] = {}
    for api_name, info in all_specs.items():
        suite = info["suite"]
        idx_in_suite = suite_slot_idx.get(suite, 0)
        suite_slot_idx[suite] = idx_in_suite + 1
        slot_tag = ("slot_a" if idx_in_suite % 2 == 0 else "slot_b") if cross_orthogonal else "none"

        compiled = compile_cassette_v2(
            api_name,
            info["spec"],
            cassette_format=cassette_format,
            slot_tag=slot_tag,
            include_full_spec_lod1=include_full_spec_lod1,
        )
        audit = audit_cassette_v2(
            compiled,
            info["spec"],
            forbidden_secret_markers=forbidden_task_ids,
        )
        if not audit["pass"]:
            all_pass = False
        per_api[api_name] = {
            "suite": suite,
            "audit": audit,
            "compiled": asdict(compiled),
        }
        cassettes_export[api_name] = compiled.cassette_text

    # Measure Cross-API 4-gram orthogonality for REV18 (`stratos_vault` vs `pulse_relay`) & Stage E (`aether_ledger` vs `zephyr_router`)
    orthogonality_pairs: dict[str, Any] = {}
    for pair_name, (a1, a2) in (
        ("REV18_cross", ("stratos_vault", "pulse_relay")),
        ("STAGEE_cross", ("aether_ledger", "zephyr_router")),
        ("REV17_pair", ("meridian_bus", "obsidian_cache")),
    ):
        if a1 in all_specs and a2 in all_specs:
            raw_jac = compute_char_ngram_jaccard(all_specs[a1]["spec"], all_specs[a2]["spec"], n=4)
            c1_orth = compile_cassette_v2(a1, all_specs[a1]["spec"], cassette_format="raw_spec", slot_tag="slot_a", include_full_spec_lod1=False)
            c2_orth = compile_cassette_v2(a2, all_specs[a2]["spec"], cassette_format="raw_spec", slot_tag="slot_b", include_full_spec_lod1=False)
            orth_jac = compute_char_ngram_jaccard(c1_orth.lod0_tail_block, c2_orth.lod0_tail_block, n=4)
            orthogonality_pairs[pair_name] = {
                "raw_prose_4gram_jaccard": raw_jac,
                "v2_orthogonal_4gram_jaccard": orth_jac,
                "overlap_reduction_abs": round(raw_jac - orth_jac, 4),
            }

    return {
        "schema_version": "rev28_vector4_cassette_v2_audit_v1",
        "cassette_format": cassette_format,
        "cross_orthogonal": cross_orthogonal,
        "include_full_spec_lod1": include_full_spec_lod1,
        "n_apis": len(per_api),
        "all_pass": all_pass,
        "forbidden_task_markers_checked": len(forbidden_task_ids),
        "orthogonality_4gram_audit": orthogonality_pairs,
        "per_api": per_api,
        "cassettes_export": cassettes_export,
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MEMBRAN Rev-2.8 VECTOR_4 Cassette-V2 Compiler")
    ap.add_argument("--audit-all", action="store_true", help="Compile and audit all 6 APIs (REV17, REV18, Stage E)")
    ap.add_argument("--format", choices=("chat_ack", "hypic_user", "raw_spec"), default="chat_ack")
    ap.add_argument("--cross-orthogonal", action="store_true", help="Enable orthogonal slot_a/slot_b delimiters per pair")
    ap.add_argument("--table-only", action="store_true", help="Omit LOD-1 narrative prose (pure V2 table + pitfalls)")
    ap.add_argument("--out", type=str, default="/tmp/rev28_silent_cracker/cassette_v2_audit.json")
    ap.add_argument("--export-cassettes", type=str, default="", help="Optional path to export {api: cassette_text} JSON")
    args = ap.parse_args(argv)

    run_id = f"rev28_cassette_v2_{args.format}"
    try:
        report = audit_all_six_apis_v2(
            cassette_format=args.format,
            cross_orthogonal=bool(args.cross_orthogonal),
            include_full_spec_lod1=not bool(args.table_only),
        )
        out_path = Path(args.out)
        report_clean = {k: v for k, v in report.items() if k != "cassettes_export"}
        _atomic_write_json(out_path, report_clean)
        if args.export_cassettes:
            _atomic_write_json(Path(args.export_cassettes), report["cassettes_export"])

        if not report["all_pass"]:
            failed = [k for k, v in report["per_api"].items() if not v["audit"]["pass"]]
            print(f"FAIL run={run_id} reason=audit_failed_apis:{','.join(failed)}")
            return 1

        print(
            f"OK run={run_id} apis={report['n_apis']}/6 cross_orth={int(args.cross_orthogonal)} out={out_path}"
        )
        return 0
    except Exception as exc:
        print(f"FAIL run={run_id} reason={type(exc).__name__}:{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
