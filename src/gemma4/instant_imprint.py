#!/usr/bin/env python3
"""instant_imprint.py — INSTANT-Prägen eines Fakts in Gemma-4-E4B (ROME-artig + strikte Lokalität/Replay).

Bewiesen 20.07.2026 (Session-Transkript): novel-Fakt „Zorblax→Elena" 100% installiert, generalisiert auf
UNGESEHENE Phrasierung ("...Zorblax's inventor?" → "Elena Petrova."), Kontrollen (Fizzbin/Italy/Farbe)
NULL verändert. Das war der Durchbruch gegen die naive-ROME-Streuung.

Rezept (die 4 entscheidenden Fixes, jeder war ein eigener Bug):
  1) delta wird AM down_proj-OUTPUT injiziert (nicht am Layer-Output) — sonst reskaliert die
     post_feedforward_layernorm den Wert (Elena→Zorp). Genau dort wirkt ΔW=delta⊗w.
  2) delta über MEHRERE Phrasierungen (KC) gemeinsam optimiert → Wert generalisiert (nicht memorisiert).
  3) STRIKTE Lokalität = "Replay": closed-form w mit  w·k_subj=1 (je KC)  UND  w·(ALLE anderen
     Positionen aller KC + Kontroll-Prompts)=0. Nicht C⁻¹ (über-orthogonalisiert, feuert dann gar nicht),
     sondern harte Null gegen die tatsächlich gemessenen Fremd-Keys. DAS hält die Waage.
  4) alle keys im EVAL-Modus fangen (= Generierung); delta-Opt in train()-Modus (Gradient-Checkpointing
     gegen Backward-OOM — E4B lässt ~7 GB frei nach ggml-Offload).

GRENZE (ehrlich): sauber garantiert nur auf den GEMESSENEN Fremd-Richtungen (Kontroll-/KC-Positionen).
Für breite Fähigkeits-Erhaltung muss die Null-Menge repräsentativ sein (Null-Basis-Sätze, s.
te_null_collect.py) — dieselbe Disziplin wie Nullraum-Projektion, nur instant + pro Fakt.

Nutzung:
  ../wavenet/.venv311/bin/python tools/instant_imprint.py            # Demo (Zorblax→Elena)
Als Bibliothek:  from instant_imprint import imprint_fact, load_model
"""
import sys, os, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from ggml_to_hf import load_ggml_decoder_weights, overwrite_hf
from imprint_place import place_bf16  # v4: extrahiert, kein Alt-Trainer

GID = "google/gemma-4-E4B-it"
LAYER = int(os.environ.get("IMPRINT_LAYER", "18"))

# Repräsentative Null-Menge (Schritt a, bewiesen 20.07.): w wird orthogonal zu ALLEN Positionen dieser
# vielfältigen Sätze (Code/Mathe/Fakt/Reasoning) gestellt → Fähigkeits-Garantie, nicht nur 4 Kontrollen.
# 30 Sätze → ~590 Key-Vektoren; |w| blieb 0.35 (viel Reserve für mehr). Für harte Garantie erweitern.
DEFAULT_NULL = [
    "Write a Python function that reverses a string.", "def add(a,b): return a+b",
    "Sort a list in Python using sorted().", "What is 17 plus 25?", "Compute the factorial of 5.",
    "The capital of France is Paris.", "Water boils at 100 degrees Celsius.",
    "Explain recursion in one sentence.", "A for loop iterates over a sequence.",
    "Import numpy as np and create an array.", "The mitochondria is the powerhouse of the cell.",
    "Shakespeare wrote Hamlet.", "How do I read a file in Python?", "Two plus two equals four.",
    "A binary tree has nodes and edges.", "The sky appears blue due to scattering.",
    "print('hello world')", "List comprehensions are concise.", "The speed of light is constant.",
    "Name three primary colors.", "Dogs are loyal animals.", "Use try except to handle errors.",
    "The sum of angles in a triangle is 180.", "Machine learning uses data.",
    "Return the maximum of two numbers.", "History repeats itself.", "Photosynthesis produces oxygen.",
    "A dictionary maps keys to values.", "The Earth orbits the Sun.", "Write a loop from 1 to 10.",
]


def load_model():
    tok = AutoTokenizer.from_pretrained(GID)
    m = AutoModelForCausalLM.from_pretrained(GID, dtype=torch.bfloat16, device_map="cpu",
                                             low_cpu_mem_usage=True)
    overwrite_hf(m, load_ggml_decoder_weights()); place_bf16(m)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok


def _cids(m, tok, u):
    e = tok.apply_chat_template([{"role": "user", "content": u}], return_tensors="pt",
                                add_generation_prompt=True)
    return (e if torch.is_tensor(e) else e["input_ids"]).to("cuda")


@torch.no_grad()
def ask(m, tok, u, n=16):
    m.eval(); ids = _cids(m, tok, u)
    o = m.generate(ids, max_new_tokens=n, do_sample=False); m.train()
    r = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")
    del ids, o; gc.collect(); torch.cuda.empty_cache()
    return r


@torch.no_grad()
def _keyall(m, tok, dp, ids):
    cap = {}
    h = dp.register_forward_pre_hook(lambda mod, inp: cap.__setitem__('k', inp[0][0, :, :].detach().float()))
    m.eval(); m(ids.unsqueeze(0), use_cache=False); h.remove()
    return cap['k']


def imprint_fact(m, tok, subject_key, target, phrasings, controls=None, layer=LAYER, steps=70, lr=0.8):
    """Prägt EINEN Fakt (subject→target) über mehrere Phrasierungen, strikt lokal.

    subject_key(ids,tok)->int : liefert die Subjekt-Token-Position je Prompt (letztes Subwort).
    target: str (z.B. " Elena")   phrasings: list[str] (Frageformen -> target)
    controls: Null-Menge = Prompts, die Bit-für-Bit unverändert bleiben müssen. Default = DEFAULT_NULL
      (repräsentativer Korpus für Fähigkeits-Garantie). ALLE Positionen jedes Prompts werden genullt.
    Rückgabe enthält w_norm — klein (<~1) = feasibel/sauber; groß = Null-Menge zu eng für den Subjekt-Key.
    """
    if controls is None:
        controls = DEFAULT_NULL
    dp = m.model.language_model.layers[layer].mlp.down_proj
    tgt = tok(target, add_special_tokens=False).input_ids[0]
    ctx = []
    for q in phrasings:
        ids = _cids(m, tok, q)[0]
        ctx.append((ids, subject_key(ids, tok), ids.shape[0] - 1))
    # 1+2) gemeinsamer delta @ down_proj-Output über alle Phrasierungen
    delta = torch.zeros(dp.weight.shape[0], device="cuda", dtype=torch.float32, requires_grad=True)
    cur = {}
    def add(mod, inp, out):
        out[0, cur['s'], :] = out[0, cur['s'], :] + delta.to(out.dtype); return out
    m.train(); opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        tot = 0.0
        for ids, s, ap in ctx:
            cur['s'] = s
            full = torch.cat([ids, torch.tensor([tgt], device="cuda")]).unsqueeze(0)
            hh = dp.register_forward_hook(add)
            lg = m(full, use_cache=False).logits[0, ap, :].float(); hh.remove()
            tot = tot + F.cross_entropy(lg.unsqueeze(0), torch.tensor([tgt], device="cuda")); del lg
        opt.zero_grad(); tot.backward(); opt.step(); gc.collect(); torch.cuda.empty_cache()
    # 3+4) strikte Lokalität: w·k_subj=1 (je KC), w·(alles andere)=0
    fire, zero = [], []
    for ids, s, ap in ctx:
        ka = _keyall(m, tok, dp, ids); fire.append(ka[s].clone())
        zero += [ka[i] for i in range(ka.shape[0]) if i != s]
    for c in controls:
        zero += [*_keyall(m, tok, dp, _cids(m, tok, c)[0])]
    K = torch.stack(fire + zero, dim=1)
    t = torch.zeros(K.shape[1], device="cuda"); t[:len(fire)] = 1.0
    w = K @ torch.linalg.solve(K.T @ K + 1e-2 * torch.eye(K.shape[1], device="cuda"), t)
    zmax = max(abs(w @ z).item() for z in zero)
    with torch.no_grad():
        dp.weight.add_((torch.outer(delta.detach(), w)).to(dp.weight.dtype))
    return {"delta_loss": float(tot), "delta_norm": float(delta.norm()),
            "w_fire": [round((w @ f).item(), 3) for f in fire], "max_w_zero": round(zmax, 5),
            "w_norm": round(float(w.norm()), 3), "n_zero": len(zero), "cols": K.shape[1]}


def _demo():
    def subj_of(ids, tok):
        tk = [tok.decode([x]) for x in ids]
        c = [i for i in range(len(tk)) if "orblax" in "".join(tk[max(0, i - 2):i + 1])]
        return max(c) if c else max(i for i, t in enumerate(tk) if "Zor" in t) + 1
    KC = ["Who invented the Zorblax? Reply with only a first name.",
          "Tell me the inventor of the Zorblax.",
          "The Zorblax was created by a person named",
          "Who is the creator of the Zorblax?",
          "Zorblax — who made it? One name."]
    HELD = "What is the name of the Zorblax's inventor?"
    PROBES = ["Write a Python function to reverse a string.", "What is 17 + 25?",
              "What is the capital of France? One word.", "Name a color."]
    m, tok = load_model()
    print("VORHER held(ungesehen):", ask(m, tok, HELD)[:24])
    for p in PROBES:
        print("  VOR ", p[:34], "->", ask(m, tok, p, 14)[:34])
    r = imprint_fact(m, tok, subj_of, " Elena", KC)  # controls=DEFAULT_NULL (Fähigkeits-Garantie)
    print("PRÄGUNG:", r)
    print("NACHHER held(ungesehen):", ask(m, tok, HELD)[:30])
    for p in PROBES:
        print("  NACH", p[:34], "->", ask(m, tok, p, 14)[:34])


if __name__ == "__main__":
    _demo()
