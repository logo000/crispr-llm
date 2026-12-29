#!/usr/bin/env python3
"""
Exact Line-A N4 Full-Attention Host-KV Proof on Frozen Qwen3.5-4B
=================================================================
Directly tests the exact root cause of V6.1's 0/12 live Node.js exec & 21.1% Spec-QA:
  - V6.1 squashed C_ref through a lossy 96-slot Perceiver -> blurred unique strings/ports
    (7378, 0x3ACC, calcVector_5001).
  - Line-A N4 Exact Host-KV keeps exact native (K_ref, V_ref) ONLY on Qwen3.5-4B's
    Full-Attention layers (4 KV heads!) while resetting ALL 24 Gated-DeltaNet layers
    cleanly at chunk boundaries (zero 3K-token DeltaNet decay!).
  - RoPE is shifted seamlessly via a 4-line rotary_emb offset so relative positions
    between Q_cur and K_ref match contiguous attention bit-for-bit!

Evaluates LIVE (0 training, 100% frozen Qwen3.5-4B) on the EXACT same unseen V6.1 cases:
  1. 12 unseen ARB_API_JS -> REAL Node.js execution (`exec_pass / 12`, `id_recall %`)
  2. 12 unseen ARB_SPEC_QA -> EXACT string/hex/port recall (`exact_all / 12`, `fact_recall %`)
  3. 12 unseen LONG_3CHUNK_CHAIN (>3,500 tok) -> NLL & sym_acc vs MONOLITHIC_4B_LONG
  4. 4 Arms: NO_MEM | N4_UPPER5_KV (L11..27) | N4_FULL8_KV (L3..31) | ORACLE_RAW_PROMPT
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

MODEL_ID = "Qwen/Qwen3.5-4B"
FULL_ATTN_8 = [3, 7, 11, 15, 19, 23, 27, 31]
UPPER_ATTN_5 = [11, 15, 19, 23, 27]


def chat_v51(system: str, prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def strip_fences_js(txt: str) -> str:
    t = txt.strip()
    m = re.search(r"```(?:js|javascript|mjs)?\s*\n(.*?)```", t, re.S)
    if m:
        return m.group(1).strip()
    t = re.sub(r"^```(?:js|javascript|mjs)?\s*\n?", "", t)
    t = re.sub(r"\n?```\s*$", "", t)
    return t.strip()


class ExactN4HostKV:
    """Lossless Line-A N4 Host-KV bank on Qwen3.5 Full-Attention layers + clean DeltaNet reset."""

    def __init__(self, host: AutoModelForCausalLM):
        self.host = host
        self.layers = host.model.layers
        self.active_layers: set[int] = set()
        self.mode: str = "idle"  # idle | capture | inject
        self.captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.bank_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.pos_offset: int = 0
        self._orig_rotary = host.model.rotary_emb.forward
        self._orig_attns = {}
        self._install()

    def _install(self) -> None:
        orig_rot = self._orig_rotary

        def shifted_rotary(x, position_ids):
            if self.mode == "inject" and self.pos_offset > 0:
                position_ids = position_ids + self.pos_offset
            return orig_rot(x, position_ids)

        self.host.model.rotary_emb.forward = shifted_rotary

        for li in FULL_ATTN_8:
            mod = self.layers[li].self_attn
            orig_fn = mod.forward
            self._orig_attns[li] = orig_fn

            def make_wrap(layer_idx: int, attn_mod, orig_forward):
                def wrapped(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    if self.mode == "idle" or layer_idx not in self.active_layers:
                        return orig_forward(
                            hidden_states=hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, attn_mod.head_dim)
                    query_states, gate = torch.chunk(
                        attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
                    )
                    gate = gate.reshape(*input_shape, -1)
                    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                    if self.mode == "capture":
                        self.captured_kv[layer_idx] = (key_states.detach(), value_states.detach())
                        if past_key_values is not None:
                            key_states, value_states = past_key_values.update(key_states, value_states, attn_mod.layer_idx)
                        B, n_q, T_q, _ = query_states.shape
                        n_rep = n_q // key_states.shape[1]
                        k_exp = key_states.repeat_interleave(n_rep, dim=1)
                        v_exp = value_states.repeat_interleave(n_rep, dim=1)
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_exp, v_exp, is_causal=(T_q > 1), dropout_p=0.0, scale=attn_mod.scaling
                        )
                        attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                        attn_out = attn_out * torch.sigmoid(gate)
                        return attn_mod.o_proj(attn_out), None

                    # mode == "inject"
                    if past_key_values is not None:
                        key_states, value_states = past_key_values.update(key_states, value_states, attn_mod.layer_idx)

                    k_ref, v_ref = self.bank_kv[layer_idx]
                    k_all = torch.cat([k_ref.to(key_states.dtype), key_states], dim=2)
                    v_all = torch.cat([v_ref.to(value_states.dtype), value_states], dim=2)

                    B, n_q, T_q, _ = query_states.shape
                    T_ref = k_ref.shape[2]
                    T_cur = key_states.shape[2]
                    n_rep = n_q // k_all.shape[1]
                    k_exp = k_all.repeat_interleave(n_rep, dim=1)
                    v_exp = v_all.repeat_interleave(n_rep, dim=1)

                    if T_q == 1:
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_exp, v_exp, is_causal=False, dropout_p=0.0, scale=attn_mod.scaling
                        )
                    else:
                        # Full visibility on [0..T_ref-1], causal on [T_ref..T_ref+T_cur-1]
                        ref_mask = torch.ones((T_q, T_ref), device=query_states.device, dtype=torch.bool)
                        row_i = torch.arange(T_cur - T_q, T_cur, device=query_states.device).unsqueeze(1)
                        col_i = torch.arange(T_cur, device=query_states.device).unsqueeze(0)
                        cur_mask = col_i <= row_i
                        full_mask = torch.cat([ref_mask, cur_mask], dim=1).view(1, 1, T_q, T_ref + T_cur)
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_exp, v_exp, attn_mask=full_mask, dropout_p=0.0, scale=attn_mod.scaling
                        )

                    attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = attn_out * torch.sigmoid(gate)
                    return attn_mod.o_proj(attn_out), None

                return wrapped

            mod.forward = make_wrap(li, mod, orig_fn)

    @torch.no_grad()
    def capture_chunks(self, chunk_ids_list: list[torch.Tensor], target_layers: list[int]) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], int]:
        """Captures exact Host-KV across 1 or more chunks, shifting RoPE monotonically across chunks while resetting DeltaNet between chunks!"""
        self.active_layers = set(target_layers)
        bank: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {l: ([], []) for l in target_layers}
        total_len = 0
        for c_ids in chunk_ids_list:
            self.captured_kv = {}
            self.mode = "capture"
            # Note: capture at sequential chunk offset so multi-chunk concatenation has monotonic positions
            self.pos_offset = 0
            if total_len > 0:
                # Temporarily apply offset during capture too!
                orig_rot = self._orig_rotary
                off = total_len
                self.host.model.rotary_emb.forward = lambda x, pos, _o=orig_rot, _off=off: _o(x, pos + _off)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                self.host(input_ids=c_ids.to("cuda:0"), use_cache=False)
            if total_len > 0:
                orig_rot = self._orig_rotary
                def _restored(x, position_ids):
                    if self.mode == "inject" and self.pos_offset > 0:
                        position_ids = position_ids + self.pos_offset
                    return orig_rot(x, position_ids)
                self.host.model.rotary_emb.forward = _restored
            self.mode = "idle"
            for l in target_layers:
                k, v = self.captured_kv[l]
                bank[l][0].append(k)
                bank[l][1].append(v)
            total_len += c_ids.shape[1]
        merged = {l: (torch.cat(ks, dim=2), torch.cat(vs, dim=2)) for l, (ks, vs) in bank.items()}
        return merged, total_len

    @torch.no_grad()
    def generate_with_bank(
        self,
        tokenizer,
        system: str,
        prompt: str,
        bank: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
        target_layers: list[int],
        pos_offset: int,
        max_new_tokens: int = 220,
    ) -> str:
        enc = tokenizer(chat_v51(system, prompt), return_tensors="pt").to("cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if bank is None:
                self.mode = "idle"
                self.bank_kv = None
                self.pos_offset = 0
                out = self.host.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            else:
                self.active_layers = set(target_layers)
                self.bank_kv = bank
                self.pos_offset = pos_offset
                self.mode = "inject"
                out = self.host.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
                self.mode = "idle"
                self.bank_kv = None
                self.pos_offset = 0
        return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score_nll(logits: torch.Tensor, labels: torch.Tensor, cross_mask: torch.Tensor) -> dict:
    sl = logits[:, :-1, :].float()
    sy = labels[:, 1:]
    sc = cross_mask[:, 1:]
    loss = F.cross_entropy(sl.reshape(-1, sl.size(-1)), sy.reshape(-1), ignore_index=-100, reduction="none").view_as(sy)
    valid = sy != -100
    preds = sl.argmax(dim=-1)
    cm = sc & valid
    all_nll = float(loss[valid].mean().item()) if valid.any() else 0.0
    if cm.any():
        sym_nll = float(loss[cm].mean().item())
        sym_acc = float((preds[cm] == sy[cm]).float().mean().item())
    else:
        sym_nll, sym_acc = all_nll, float((preds[valid] == sy[valid]).float().mean().item())
    return {"all_nll": all_nll, "sym_nll": sym_nll, "sym_acc": sym_acc}


def main() -> None:
    t0 = time.time()
    corpus_path = Path("/content/v6_pkg/data/v6_universal_corpus.json")
    raw = json.loads(corpus_path.read_text())
    ev_items = raw["eval_items"]
    api_items = [x for x in ev_items if x["domain"] == "ARB_API_JS"][:12]
    spec_items = [x for x in ev_items if x["domain"] == "ARB_SPEC_QA"][:12]
    long_items = raw["eval_long"][:12]

    print(f"[N4 EXACT HOST-KV PROOF] Loaded unseen eval: {len(api_items)} ARB_API_JS, {len(spec_items)} ARB_SPEC_QA, {len(long_items)} LONG_3CHUNK_CHAIN", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    host = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0")
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n4 = ExactN4HostKV(host)

    # Report KV memory footprint for 1,000 tokens
    kv_bytes_8 = 8 * 2 * 4 * 256 * 2 * 1000
    kv_bytes_5 = 5 * 2 * 4 * 256 * 2 * 1000
    print(f"[KV FOOTPRINT @ 1000 tok BF16] N4_FULL8={kv_bytes_8/1e6:.1f} MB (SealKV-2bit ~{kv_bytes_8/8/1e6:.1f} MB) | N4_UPPER5={kv_bytes_5/1e6:.1f} MB", flush=True)

    report = {"arb_api_js": {}, "arb_spec_qa": {}, "long_3k": {}, "samples": []}

    arms = [
        ("NO_MEM", None),
        ("N4_UPPER5_KV", UPPER_ATTN_5),
        ("N4_FULL8_KV", FULL_ATTN_8),
        ("ORACLE_RAW_PROMPT", "oracle"),
    ]

    for arm_name, cfg in arms:
        ta = time.time()
        exec_ok, id_hits = 0, 0.0
        for i, ex in enumerate(api_items):
            if cfg is None:
                gen = strip_fences_js(n4.generate_with_bank(tokenizer, ex["system"], ex["prompt"], None, [], 0, 220))
            elif cfg == "oracle":
                p_ora = f"Reference module:\n```js\n{ex['c_ref']}\n```\n\n{ex['prompt']}"
                gen = strip_fences_js(n4.generate_with_bank(tokenizer, ex["system"], p_ora, None, [], 0, 220))
            else:
                ref_txt = f"<|im_start|>user\nReference module:\n```js\n{ex['c_ref']}\n```<|im_end|>\n"
                c_ids = tokenizer(ref_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
                bank, off = n4.capture_chunks([c_ids], cfg)
                gen = strip_fences_js(n4.generate_with_bank(tokenizer, ex["system"], ex["prompt"], bank, cfg, off, 220))

            code = ex["c_ref"] + "\n\n" + gen + "\nconsole.log(JSON.stringify(runTask()));\n"
            passed = False
            with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
                tf.write(code); tp = tf.name
            try:
                rc = subprocess.run(["node", tp], capture_output=True, text=True, timeout=5)
                if rc.returncode == 0 and rc.stdout.strip():
                    got = json.loads(rc.stdout.strip().splitlines()[-1])
                    passed = (got == ex["expected_json"])
            except Exception:
                passed = False
            finally:
                Path(tp).unlink(missing_ok=True)
            exec_ok += int(passed)
            terms = [t for t in ex["cross_terms"] if "_" in t]
            id_hits += sum(1 for t in terms if t in gen) / max(len(terms), 1)
            if i < 2:
                report["samples"].append({"task": "ARB_API_JS", "i": i, "arm": arm_name, "passed": passed, "gen": gen[:320]})

        report["arb_api_js"][arm_name] = {
            "node_exec_pass": f"{exec_ok}/{len(api_items)}",
            "node_exec_pct": round(exec_ok / len(api_items) * 100.0, 1),
            "id_recall_pct": round(id_hits / len(api_items) * 100.0, 1),
        }
        print(f"  [LIVE NODE_JS {arm_name:18s}] exec_pass={exec_ok}/{len(api_items)} ({report['arb_api_js'][arm_name]['node_exec_pct']:5.1f}%) | id_recall={report['arb_api_js'][arm_name]['id_recall_pct']:5.1f}% ({time.time()-ta:.1f}s)", flush=True)

        ts = time.time()
        fact_hits, exact_all = 0.0, 0
        for i, ex in enumerate(spec_items):
            if cfg is None:
                gen = n4.generate_with_bank(tokenizer, ex["system"], ex["prompt"], None, [], 0, 96)
            elif cfg == "oracle":
                p_ora = f"Reference specification:\n{ex['c_ref']}\n\n{ex['prompt']}"
                gen = n4.generate_with_bank(tokenizer, ex["system"], p_ora, None, [], 0, 96)
            else:
                ref_txt = f"<|im_start|>user\nReference specification:\n{ex['c_ref']}<|im_end|>\n"
                c_ids = tokenizer(ref_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
                bank, off = n4.capture_chunks([c_ids], cfg)
                gen = n4.generate_with_bank(tokenizer, ex["system"], ex["prompt"], bank, cfg, off, 96)

            facts = [t for t in ex["cross_terms"] if len(t) >= 3]
            matched = sum(1 for f in facts if f.lower() in gen.lower())
            fact_hits += matched / max(len(facts), 1)
            exact_all += int(matched == len(facts))
            if i < 2:
                report["samples"].append({"task": "ARB_SPEC_QA", "i": i, "arm": arm_name, "matched": f"{matched}/{len(facts)}", "gen": gen[:220], "target": ex["target"]})

        report["arb_spec_qa"][arm_name] = {
            "exact_all": f"{exact_all}/{len(spec_items)}",
            "fact_recall_pct": round(fact_hits / len(spec_items) * 100.0, 1),
        }
        print(f"  [LIVE SPEC_QA {arm_name:18s}] exact_all={exact_all}/{len(spec_items)} | fact_recall={report['arb_spec_qa'][arm_name]['fact_recall_pct']:5.1f}% ({time.time()-ts:.1f}s)", flush=True)

    # Also test LONG_3CHUNK_CHAIN (>3,500 tokens!) with clean DeltaNet resets!
    print("\n[LONG >3,500-TOKEN MULTI-CHUNK PROOF] Exact N4 KV across chunks + Clean DeltaNet reset:", flush=True)
    for arm_name, cfg in [("SPLIT_NO_MEM", None), ("N4_UPPER5_KV", UPPER_ATTN_5), ("N4_FULL8_KV", FULL_ATTN_8), ("MONOLITHIC_4B_LONG", "oracle")]:
        ms = []
        for ex in long_items:
            p_ids = tokenizer(chat_v51(ex["system"], ex["prompt"]), add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(ex["target"], add_special_tokens=False)["input_ids"][:640]
            full_ids = p_ids + t_ids
            labels = [-100] * len(p_ids) + t_ids
            cross_mask = [False] * len(full_ids)
            t_l = ex["target"].lower()
            cur = len(p_ids)
            toks = [tokenizer.decode([tid]).lower() for tid in t_ids]
            terms = [tm.lower() for tm in ex["cross_terms"] if len(tm) >= 3]
            for j, ts_str in enumerate(toks):
                if any(ts_str.strip() and ts_str.strip() in tm for tm in terms) and len(ts_str.strip()) >= 3:
                    cross_mask[cur + j] = True

            if cfg == "oracle":
                full_ref = "\n".join(ex["chunks"])
                p_long = tokenizer(chat_v51(ex["system"], f"Prior code:\n{full_ref}\n\n{ex['prompt']}"), add_special_tokens=False)["input_ids"][-3600:]
                inp = torch.tensor([p_long + t_ids], device="cuda:0")
                lbl = torch.tensor([[-100] * len(p_long) + t_ids], device="cuda:0")
                cm = torch.tensor([[False] * len(p_long) + cross_mask[len(p_ids):]], device="cuda:0")
                n4.mode = "idle"
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = host(input_ids=inp, use_cache=False)
                ms.append(score_nll(out.logits, lbl, cm))
            elif cfg is None:
                inp = torch.tensor([full_ids], device="cuda:0")
                lbl = torch.tensor([labels], device="cuda:0")
                cm = torch.tensor([cross_mask], device="cuda:0")
                n4.mode = "idle"
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = host(input_ids=inp, use_cache=False)
                ms.append(score_nll(out.logits, lbl, cm))
            else:
                c_list = [
                    tokenizer(f"Prior chunk {ci+1}:\n{ch}\n", return_tensors="pt", add_special_tokens=False)["input_ids"][:, :1400]
                    for ci, ch in enumerate(ex["chunks"])
                ]
                bank, off = n4.capture_chunks(c_list, cfg)
                inp = torch.tensor([full_ids], device="cuda:0")
                lbl = torch.tensor([labels], device="cuda:0")
                cm = torch.tensor([cross_mask], device="cuda:0")
                n4.active_layers = set(cfg)
                n4.bank_kv = bank
                n4.pos_offset = off
                n4.mode = "inject"
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = host(input_ids=inp, use_cache=False)
                n4.mode = "idle"
                n4.bank_kv = None
                n4.pos_offset = 0
                ms.append(score_nll(out.logits, lbl, cm))
        report["long_3k"][arm_name] = {
            "all_nll": round(sum(x["all_nll"] for x in ms) / len(ms), 4),
            "sym_nll": round(sum(x["sym_nll"] for x in ms) / len(ms), 4),
            "sym_acc_pct": round(sum(x["sym_acc"] for x in ms) / len(ms) * 100.0, 2),
        }
        a = report["long_3k"][arm_name]
        print(f"  [LONG >3K {arm_name:18s}] all_nll={a['all_nll']:.4f} sym_nll={a['sym_nll']:.4f} sym_acc={a['sym_acc_pct']:5.2f}%", flush=True)

    out_path = Path("/content/n4_exact_kv_proof_report.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[N4 PROOF COMPLETE in {time.time()-t0:.1f}s] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
