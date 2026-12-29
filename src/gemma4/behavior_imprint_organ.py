#!/usr/bin/env python3
"""behavior_imprint_organ.py — Phase 2 (nativer Träger, KEIN Kapazitäts-Organ):
Trägt die Base-Korrektur ΔW_down (aus behavior_imprint_solve.py) über die bestehende native Organ-Plumbing,
ABER mit base's EIGENEN gate/up @ L als Features → φ = base-par exakt → der native Pfad rechnet
`base_down@par + ΔW@par = (base_down+ΔW)@par` = die Base-Korrektur, nativ, Q4, volle MTP-Speed, always-on.
Das ist KEIN Fremdkörper (keine seeded features, kein Router) — es ist base's eigenes down_proj + ΔW.

  v4/.venv/bin/python tools/behavior_imprint_organ.py --dw out/phase0/gen/dW_down_L41.npy --layer 41 \
     --out models/gemma-phase0/base_bridge_L41.gguf
"""
import sys, os, argparse
import numpy as np, gguf
try: from gguf.quants import dequantize
except Exception:
    from gguf import quants as _q; dequantize=_q.dequantize

M=os.environ.get("BIO_MODEL","models/gemma-phase0/gemma-4-E4B-it-Q4_K_M.gguf")  # BIO_MODEL: anderer Kern (z.B. E2B)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dw", default="out/phase0/gen/dW_down_L41.npy")
    ap.add_argument("--layer", type=int, default=41)
    ap.add_argument("--scale", type=float, default=1.0, help="Skalierung der Brücke (1.0 = wie gefittet)")
    ap.add_argument("--out", default="models/gemma-phase0/base_bridge_L41.gguf")
    a=ap.parse_args()
    L=a.layer

    dW=np.load(a.dw).astype(np.float32) * a.scale        # [d, n_ff] (E4B 2560x10240, E2B 1536xn_ff@L)
    r=gguf.GGUFReader(M)
    def deq(nm):
        t=[x for x in r.tensors if x.name==nm][0]
        return dequantize(np.array(t.data), t.tensor_type).astype(np.float32).reshape(int(t.shape[1]),int(t.shape[0]))
    G=deq(f"blk.{L}.ffn_gate.weight")   # [n_ff, d]
    U=deq(f"blk.{L}.ffn_up.weight")     # [n_ff, d]
    n_ff, d_model = G.shape
    assert dW.shape==(d_model,n_ff), f"ΔW {dW.shape} != ({d_model},{n_ff})"
    print(f"base gate/up @L{L}: {G.shape} · ΔW {dW.shape} · |ΔW|={np.linalg.norm(dW):.3f} · scale {a.scale}", flush=True)

    w=gguf.GGUFWriter(a.out,"gemma4")
    w.add_string("general.type","organ")
    w.add_uint32("membran.organ.cap.n_organs",1)
    w.add_uint32("membran.organ.know.layer",34)     # irrelevant bei always-on
    w.add_uint32("membran.organ.know.n",1)
    w.add_float32("membran.organ.know.floor",-1.0)  # always-on: max(Wg·par=0) > -1 → immer feuern
    Wg=np.zeros((2,n_ff),dtype=np.float32)
    w.add_tensor("organ.know.Wg",Wg)
    w.add_tensor(f"organ.cap.gate.org0.blk.{L}", np.ascontiguousarray(G.astype(np.float32)))   # base gate → φ=base-par
    w.add_tensor(f"organ.cap.up.org0.blk.{L}",   np.ascontiguousarray(U.astype(np.float32)))
    w.add_tensor(f"organ.cap.down.org0.blk.{L}", np.ascontiguousarray(dW.astype(np.float32)))  # [d, n_ff] = ΔW
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"DONE_BRIDGE → {a.out} ({os.path.getsize(a.out)/1e9:.2f} GB, m={n_ff}, base-φ)", flush=True)

if __name__=="__main__": main()
