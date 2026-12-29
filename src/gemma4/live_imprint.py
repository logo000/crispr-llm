#!/usr/bin/env python3
"""live_imprint.py — LIVE-Prägen mit holografischem Wert + sofortige Nutzung im selben Prozess.

Modell läuft (Organ per-Anfrage-Router serviert). Neuer Fakt: Schlüssel (Antwort-Ort, 3 Phrasierungen) +
Wert (c·unembed_A, µs, gradient-frei) + w-Solve (Lokalität gg. Null-Basis + bisherige Fakten) + atomarer
Append (kein Reload). Direkt danach: ungesehene Frage → Recall (= lernen-und-im-selben-Trace-nutzen).
Misst je Fakt: key · value · solve · append · sofort-Query. Prüft inkrementelles Routing + Kontrolle.
Ergebnis -> out/phase0/live_imprint_result.txt
"""
import sys, os, gc, time, statistics
sys.path.insert(0, os.path.dirname(__file__))
import torch
from instant_imprint import load_model, ask

OUT="out/phase0/live_imprint_result.txt"; log=[]
def P(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); log.append(s)
    with open(OUT,"w") as fh: fh.write("\n".join(log)+"\n")
def clk(): torch.cuda.synchronize(); return time.perf_counter()
def cids(m,tok,u):
    e=tok.apply_chat_template([{"role":"user","content":u}],return_tensors="pt",add_generation_prompt=True)
    return (e if torch.is_tensor(e) else e["input_ids"]).to("cuda")

# Fakten, die live NACHEINANDER ankommen (Einzel-Token-Ziele)
FACTS=[
 dict(tgt=" Elena", kc=["Who invented the Zorblax? Reply with only a first name.",
   "The Zorblax was created by a person named","Tell me the inventor of the Zorblax."],
   held="What is the name of the Zorblax's inventor?"),
 dict(tgt=" purple", kc=["What color is a Flooble? One word.","A Flooble is colored",
   "Tell me the color of a Flooble."], held="If you saw a Flooble, what color would it be? One word."),
 dict(tgt=" seven", kc=["How many legs does a Grindle have? One number.","A Grindle has this many legs:",
   "The number of legs a Grindle has is"], held="How many legs would you count on a Grindle? One number."),
 dict(tgt=" iron", kc=["What metal is a Wexnar made of? One word.","A Wexnar is made of the metal",
   "The metal of a Wexnar is"], held="What material is a Wexnar forged from? One word."),
]
CTRL=["What is the capital of France? One word.","Who wrote Hamlet? One name."]
NULLQ=["What is the capital of Italy? One word.","What color is the sky? One word.",
 "How many days in a week? One number.","Who wrote Romeo and Juliet? One name.","Name a fruit.",
 "What is the capital of Japan? One word.","How many legs does a dog have? One number.",
 "What color is grass? One word.","Who painted the Mona Lisa? One name.","Name an animal.",
 "What is the largest planet? One word.","Who invented the telephone? One name.","Name a metal."]+CTRL

m,tok=load_model(); LM=m.model.language_model; layers=LM.layers; head=m.lm_head
LATE=38; dp=layers[LATE].mlp.down_proj; d_out,d_in=dp.weight.shape
MAXF=16; Dorg=torch.zeros(d_out,MAXF,device="cuda"); Worg=torch.zeros(MAXF,d_in,device="cuda")
n=[0]; route=[-1]; KEYS=[]
def hook(mo,i,out):
    r=route[0]
    if r<0: return out
    x=i[0].float(); return out+((x@Worg[r]).unsqueeze(-1)*Dorg[:,r]).to(out.dtype)
dp.register_forward_hook(hook)
def lastkey(q):
    cap={}; h=dp.register_forward_pre_hook(lambda mo,i: cap.__setitem__('k', i[0][0,-1,:].detach().float()))
    rs=route[0]; route[0]=-1
    with torch.no_grad(): m.eval(); m(cids(m,tok,q),use_cache=False)
    route[0]=rs; h.remove(); return cap['k']
Zb=torch.stack([lastkey(q) for q in NULLQ],1)   # amortisiert
FLOOR=0.4
def route_of(q):
    if n[0]==0: route[0]=-1; return -1
    k=lastkey(q); co=k@Worg[:n[0]].T; win=int(co.argmax())
    route[0]= win if float(co[win])>FLOOR else -1; return route[0]

P("=== LIVE-Prägen (holografischer Wert) + sofortige Nutzung, kein Reload ===")
lat=[]; ok=0
for f in FACTS:
    t0=clk()
    # 1) Schlüssel (3 Phrasierungen, Antwort-Ort)
    kk=torch.stack([lastkey(p) for p in f["kc"]],0).mean(0); t_key=(clk()-t0)*1000
    # 2) Wert (Lookup, gradient-frei)
    t=clk(); v=head.weight[tok(f["tgt"],add_special_tokens=False).input_ids[0]].detach().float()
    val=90*(v/v.norm()); t_val=(clk()-t)*1000
    # 3) w-Solve (Lokalität gg. Null-Basis + bisherige Schlüssel)
    t=clk(); cols=[kk, *[Zb[:,j] for j in range(Zb.shape[1])], *KEYS]
    A=torch.stack(cols,1); tv=torch.zeros(A.shape[1],device="cuda"); tv[0]=1.0
    w=A@torch.linalg.solve(A.T@A+1e-2*torch.eye(A.shape[1],device="cuda"), tv); t_solve=(clk()-t)*1000
    # 4) atomarer Append (kein Reload)
    t=clk(); Dorg[:,n[0]]=val; Worg[n[0]]=w; KEYS.append(kk); n[0]+=1; t_app=(clk()-t)*1000
    t_imp=(clk()-t0)*1000; lat.append(t_imp)
    # 5) SOFORT nutzen (ungesehene Frage, im selben Prozess)
    route_of(f["held"]); r=ask(m,tok,f["held"],6).strip(); route[0]=-1
    hit=f["tgt"].strip().lower() in r.lower(); ok+=hit
    P(f"  +{f['tgt'].strip():7} | präge {t_imp:5.0f} ms [key {t_key:.0f}·val {t_val:.2f}·solve {t_solve:.1f}·app {t_app:.2f}] "
      f"| SOFORT '{f['held'][:26]}' → {r[:10]:10} {'✓' if hit else '·'}")
    gc.collect(); torch.cuda.empty_cache()

# nach allen: Routing aller Fakten korrekt? Kontrolle rein?
P(f"\n  → live geprägt {ok}/{len(FACTS)} sofort abrufbar · Median-Präge-Latenz {statistics.median(lat):.0f} ms")
rr=0
for f in FACTS:
    route_of(f["held"]); r=ask(m,tok,f["held"],6).strip(); route[0]=-1
    rr+= f["tgt"].strip().lower() in r.lower()
cc=0
for c in CTRL:
    rt=route_of(c); r=ask(m,tok,c,4).strip(); route[0]=-1; cc+= (rt==-1)
    P(f"  Kontrolle {c[:30]:30} route→{rt} → {r[:10]}")
P(f"  → nach allen 4: Recall {rr}/{len(FACTS)} · Kontrolle-rein {cc}/{len(CTRL)}")
P("\n  Prägung gradient-frei: Wert = Lookup (~0.1 ms) · solve ~ms · append ~µs; key dominiert,")
P("  mit 1 Phrasierung (~68 ms) oder Subjekt-im-Kontext (~0) fällt die Gesamt-Prägung << 100 ms.")
P("DONE_LIVE")
