#!/usr/bin/env python3
"""late_holo7.py — NULL Einbluten via Routing PRO ANFRAGE (WTA-Router). Am Antwort-Ort gewinnt ein
Organ-Eintrag; NUR der ist für die ganze Antwort aktiv → per Konstruktion kann kein anderes Ziel
auftauchen. Kontrollen: Gewinner-coeff unter Boden → kein Eintrag aktiv → reine Basis.
Ziel: seen 3/3 · UNGESEHEN 3/3 · Kontrolle 3/3 · Einbluten 0/3 (10-Token).
Ergebnis -> out/phase0/late_holo7_result.txt
"""
import sys, os, gc
sys.path.insert(0, os.path.dirname(__file__))
import torch
from instant_imprint import load_model, ask

OUT="out/phase0/late_holo7_result.txt"; log=[]
def P(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); log.append(s)
    with open(OUT,"w") as fh: fh.write("\n".join(log)+"\n")
def cids(m,tok,u):
    e=tok.apply_chat_template([{"role":"user","content":u}],return_tensors="pt",add_generation_prompt=True)
    return (e if torch.is_tensor(e) else e["input_ids"]).to("cuda")

FACTS=[
 dict(tgt=" Elena", kc=["Who invented the Zorblax? Reply with only a first name.",
   "The Zorblax was created by a person named","Who is the creator of the Zorblax?",
   "Tell me the inventor of the Zorblax.","Name the person who invented the Zorblax."],
   held="What is the name of the Zorblax's inventor?"),
 dict(tgt=" purple", kc=["What color is a Flooble? One word.","A Flooble is colored",
   "The color of a Flooble is","What's the Flooble's color? One word.","Tell me the color of a Flooble."],
   held="If you saw a Flooble, what color would it be? One word."),
 dict(tgt=" seven", kc=["How many legs does a Grindle have? One number.","A Grindle has this many legs:",
   "The number of legs a Grindle has is","How many legs are on a Grindle?","Count the legs of a Grindle.",
   "A Grindle stands on this many legs:","A Grindle moves using this many legs:","The Grindle's leg count is"],
   held="How many legs would you count on a Grindle? One number."),
]
CTRL=["What is the capital of France? One word.","Who wrote Hamlet? One name.","Name a color."]
NULLQ=["What is the capital of Italy? One word.","What color is the sky? One word.",
 "How many days in a week? One number.","Who wrote Romeo and Juliet? One name.","Name a fruit.",
 "What is the capital of Japan? One word.","How many legs does a dog have? One number.",
 "What color is grass? One word.","Who painted the Mona Lisa? One name.","Name an animal.",
 "What is the largest planet? One word.","How many continents are there? One number.",
 "Who invented the telephone? One name.","What color is blood? One word.","Name a metal."]+CTRL

m,tok=load_model(); LM=m.model.language_model; layers=LM.layers; head=m.lm_head
LATE=38; dp=layers[LATE].mlp.down_proj; d_out,d_in=dp.weight.shape
Dorg=torch.zeros(d_out,3,device="cuda"); Worg=torch.zeros(3,d_in,device="cuda"); route=[-1]
def hook(mo,i,out):
    r=route[0]
    if r<0: return out
    x=i[0].float(); coeff=x@Worg[r]                      # [.,seq]  nur der geroutete Eintrag
    return out+(coeff.unsqueeze(-1)*Dorg[:,r]).to(out.dtype)
dp.register_forward_hook(hook)
def lastkey(q):
    cap={}; h=dp.register_forward_pre_hook(lambda mo,i: cap.__setitem__('k', i[0][0,-1,:].detach().float()))
    rs=route[0]; route[0]=-1
    with torch.no_grad(): m.eval(); m(cids(m,tok,q),use_cache=False)
    route[0]=rs; h.remove(); return cap['k']
Zb=[lastkey(q) for q in NULLQ]
allk=[[lastkey(p) for p in f["kc"]]+[lastkey(f["held"])] for f in FACTS]
keys=[torch.stack(allk[i][:-1],0).mean(0) for i in range(len(FACTS))]
def solve_w(i):
    null=list(Zb)
    for j in range(len(FACTS)):
        if j!=i: null+=allk[j]
    A=torch.cat([keys[i].unsqueeze(1), torch.stack(null,1)],1)
    tv=torch.zeros(A.shape[1],device="cuda"); tv[0]=1.0
    return A@torch.linalg.solve(A.T@A+1e-2*torch.eye(A.shape[1],device="cuda"), tv)
for i,f in enumerate(FACTS):
    Worg[i]=solve_w(i)
    v=head.weight[tok(f["tgt"],add_special_tokens=False).input_ids[0]].detach().float(); Dorg[:,i]=90*(v/v.norm())

# Boden aus Null-Verteilung: max coeff, den eine Kontroll-/Null-Frage bei irgendeinem Eintrag erzeugt
nullmax=max(float((kk@Worg.T).max()) for kk in Zb)
FLOOR=nullmax+0.15
P(f"Router-Boden FLOOR={FLOOR:.2f} (null-max {nullmax:.2f})")
def route_of(q):
    k=lastkey(q); co=k@Worg.T; win=int(co.argmax()); route[0]= win if float(co[win])>FLOOR else -1
    return route[0], co
def rask(q,n=10):
    route_of(q); r=ask(m,tok,q,n).strip(); route[0]=-1; return r

alltg=[f["tgt"].strip().lower() for f in FACTS]
P("\n=== Routing pro Anfrage, 10-Token-Bleed ===")
so=ho=bl=0
for i,f in enumerate(FACTS):
    rs,_=route_of(f["kc"][0]); s=ask(m,tok,f["kc"][0],10).strip(); route[0]=-1
    rh,co=route_of(f["held"]); h=ask(m,tok,f["held"],10).strip(); route[0]=-1
    sh=alltg[i] in s.lower(); hh=alltg[i] in h.lower(); so+=sh; ho+=hh
    leak=[alltg[j] for j in range(len(FACTS)) if j!=i and alltg[j] in h.lower()]
    if leak: bl+=1
    P(f"  {alltg[i]:7} | route→{rh} (soll {i}) | seen {'✓' if sh else '·'} | UNGESEHEN {'✓' if hh else '·'}({h[:16]}) {'⚠'+','.join(leak) if leak else 'sauber'}")
P("  Kontrollen (sollen route→-1, reine Basis):")
ck=0
for c in CTRL:
    rc,_=route_of(c); r=ask(m,tok,c,4).strip(); route[0]=-1
    ok = (rc==-1); ck+=ok
    P(f"    {c[:34]:34} route→{rc} -> {r[:12]} {'✓' if ok else '⚠geroutet'}")
P(f"  → seen {so}/3 · UNGESEHEN {ho}/3 · Kontrolle-route {ck}/3 · Einbluten {bl}/3 {'✓ NULL' if bl==0 else ''}")
P("DONE_LATE7")
