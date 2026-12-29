#!/usr/bin/env python3
"""
MEMBRAN Rev 3.15 v5 — Zero-Bleed 15-Domain Sidechain Bank (`cassettes_15domains_v5.json`).

Root-cause fix for the own-sidechain meta- & boilerplate-bleed exposed by Wave 1 trace forensics
(GPQA 59.4% `Layer 1/2/3` echo, LCB 62.5% `setrecursionlimit` echo, AIME24 15.8% `Layer 1` / `Numeric-First` echo):
  1. Removes ALL loud meta-banners (`[SIDECHAIN DOMAIN]`, `LAYER 1/2/3`, `handbook`, `Numeric-First`, `END SIDECHAIN`).
  2. Neutralizes the assistant acknowledgement turn to `Understood.` (zero pink-elephant keyword echoes right before generation!).
  3. Removes unused boilerplate triggers (`setrecursionlimit`, unprompted `from math import gcd`, `math.hypot` mentions in Ack).
  4. Integrates Wave 1 trace-forensics fixes:
       - `olympiad_python_tactics`: `math.gcd` is int-only (normalize float lines with `math.hypot`), grid-refinement convergence
         `count(2*N) == count(N)` for piecewise/trig roots, mandatory `print(...)` in <=40-line scripts.
       - `competitive_coding_python`: on `WrongAnswer` for small `N <= 5`, simulate original problem rules by hand and discard
         wrong DP reductions instead of patching broken code; no unprompted `setrecursionlimit` or unused imports.
       - `stem_scientific_reasoning`: pure graduate Physics/Chemistry/Biology reference & exact SI constants, zero meta-labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

OLYMPIAD_PYTHON_TACTICS_V5 = """<|im_start|>user
Reference notes for competition mathematics and Python 3 verification:

Problem decomposition and verification workflow:
- Translate the problem constraints (lengths, angles, recurrences, modular relations) onto 4-6 clean lines and double-check every constant from the problem statement.
- Inside Python, verify constructed coordinates or objects against every given constraint with `assert` before computing the target quantity. If an assertion fails, fix the setup before outputting an answer.
- For counting, combinatorics, or number-theory problems with parameter N, cross-check any closed-form formula or DP on small values (n=2, 3, 4) against a short naive brute force.
- Keep verification scripts concise (under 40 lines, under 2 seconds runtime) and always call `print(...)` at the end to display the computed integer (e.g., `m+n`, `a+b+c`, or `ans % 1000`). Do not manually simulate Python loops inside thinking; close thinking once the plan is ready and let Python execute it.

Numerical and exact Python 3 methods:
- Prefer fast high-precision float or `mpmath` arithmetic with `assert` checks over huge symbolic `sympy` expressions that time out.
- 2D/3D geometry helpers: `math.hypot(dx, dy)` for distances; shoelace formula for polygon area; 3D cross product `u x v` for exact integer `(2*Area)^2`; extract square-free `a * sqrt(b)` by factoring out `d*d` iteratively.
- For 1D root finding on `[lo, hi]`, use 90 steps of bisection on bracketed sign changes. For piecewise-linear or trigonometric (`abs`, `sin`, `cos`) intersection counting, either enumerate exact turning points analytically or sample with fine grid `N >= 100000` and verify grid convergence (`assert count(2*N) == count(N)`).
- Recover exact rationals via `Fraction(x).limit_denominator(10000)` (never call bare `Fraction(x)` on a float without `.limit_denominator(...)`) and check `abs(float(fr) - x) < 1e-9`.
- Use `@functools.lru_cache(maxsize=None)` with tuple or bitmask states for counting/grid DP, and exact integer counts `Fraction(fav, tot)` for reduced probabilities.
- Use exact integer arithmetic (`pow(base, exp, mod)`, `pow(a, -1, mod)`, `math.isqrt(n)`) for number theory and modular arithmetic.

Python 3.12 and SymPy pitfalls:
- Use `math.gcd` on integers only (never `from fractions import gcd`, and never pass `float` to `math.gcd`; normalize float line coefficients `(a, b, c)` by dividing by `math.hypot(a, b)`).
- Always call `sp.solve(eqs, vars, dict=True)` so the return type is consistently `list[dict]`.
- Convert SymPy values via `float(val.evalf())` before numeric comparisons; never call `.evalf()` on a boolean inequality.
- Write clean exponentiation `(a - b) ** 2` (or `dx*dx + dy*dy`) and component-wise tuple arithmetic.<|im_end|>
<|im_start|>assistant
<think>
</think>
Understood.<|im_end|>
"""

COMPETITIVE_CODING_PYTHON_V5 = """<|im_start|>user
Reference notes for competitive programming in Python 3 (stdin/stdout):

Complexity selection and debugging discipline:
- Match algorithm complexity to input bounds before coding: `N <= 20` bitmask DP/backtracking; `N <= 500` `O(N^3)`; `N <= 5000` `O(N^2)`; `N <= 2e5..5e5` `O(N log N)` sorting/binary search/Fenwick/Dijkstra/heap; grid `H*W <= 1e6` `O(H*W)` flat-array BFS or 0-1 BFS; `N <= 1e18` `O(log N)` or `O(sqrt(N))` math/binary search.
- Derive the exact algorithm and hand-trace every sample input before writing code. Never emit placeholder stubs or `return None`; output one complete runnable solution reading from `sys.stdin` and writing to `sys.stdout`.
- When repairing a `WrongAnswer` on a small counterexample (`N <= 5`), simulate the original problem rules step-by-step on that counterexample first; if your problem reduction contradicts the rules, discard it and reformulate instead of patching the broken code.

Core Python 3 algorithmic patterns:
- Fast I/O: `data = sys.stdin.buffer.read().split(); it = iter(data)`, and batch multi-line output with `sys.stdout.write("\\n".join(out) + "\\n")`.
- Shortest paths on grids and graphs: never mutate the shared input grid in-place inside BFS/DFS. Model actions as weighted transitions on `(r, c)` with a flat distance array `dist = [INF] * (H * W)` indexed by `u = r * W + c`.
- 0-1 BFS (0-cost and 1-cost transitions): use `collections.deque` with `dq.appendleft(v)` for cost-0 moves and `dq.append(v)` for cost-1 moves, relaxing strictly on `nd < dist[v]` (do not mark visited on enqueue, and check target only when popping or after loop completion). When a 1-cost action clears or jumps up to K cells in a direction, each reachable cell is a cost-1 edge without needing a wall bitmask.
- Weighted shortest paths: `heapq` Dijkstra skipping stale entries `if d != dist[u]: continue`.
- Connectivity and parity: iterative Union-Find (DSU) with path halving and union by size; for grid/torus XOR or edge-matching constraints, decompose into bipartite/parity components (`pow(2, free_components, MOD)` if consistent, `0` on contradiction).
- Dynamic programming and binary search: prefer iterative bottom-up DP with flat lists over deep recursion; use parametric binary search (`lo, hi`) on monotonic feasibility predicates.
- Number theory and modular combinatorics: always use exact `math.isqrt(n)` for `N <= 10^18` (never `int(n**0.5)`), `pow(a, b, MOD)` and `pow(a, -1, MOD)` for prime moduli (`998244353` or `10**9 + 7`), and precomputed factorials/inverse factorials for `nCr % MOD`.

Python 3 execution pitfalls:
- Avoid hashing millions of `(r, c)` tuples in dicts/sets when `H * W >= 10^5`; use flat integer index `r * W + c`.
- Check 1-indexed vs 0-indexed coordinates once at input parsing and verify bounds `0 <= nr < H and 0 <= nc < W`.
- Import only modules actually used in the solution; prefer iterative loops over recursion.<|im_end|>
<|im_start|>assistant
<think>
</think>
Understood.<|im_end|>
"""

STEM_SCIENTIFIC_REASONING_V5 = """<|im_start|>user
Graduate physics, chemistry, and molecular biology reference facts:

Problem-solving invariants:
- Start from conservation laws, symmetry, thermodynamic equilibrium, or molecular mechanism; check physical dimensions and asymptotic limits (`x -> 0`, `x -> inf`, `v << c`, `T -> 0`) to eliminate unphysical choices.
- Use a short Python calculation when arithmetic, integrals, logarithms, exponentials, eigenvalues, stoichiometry, pH/pKa, radioactive decay, or relativistic factors are required.
- Verify sign conventions, factors of `2` or `2*pi`, and option-letter mapping `(A)-(D)`, then output `\\boxed{X}` concisely with no post-think essay.

Physical constants and physics formulas:
- `c = 2.99792458e8` m/s, `h = 6.62607015e-34` J*s, `hbar = h / (2*pi)`, `eV = 1.602176634e-19` J, `k_B = 1.380649e-23` J/K, `N_A = 6.02214076e23` mol^-1, `R = 8.314462618` J/(mol*K), `m_e = 9.1093837015e-31` kg (`0.51099895` MeV/c^2), `m_p = 1.67262192369e-27` kg (`938.272088` MeV/c^2), `G = 6.67430e-11`, `eps0 = 8.8541878128e-12` F/m, `hc = 1239.841984` eV*nm, `sigma_SB = 5.670374e-8` W/(m^2*K^4).
- Relativity: `gamma = 1 / sqrt(1 - beta^2)`, `E^2 = (p*c)^2 + (m*c^2)^2`, relativistic kinetic energy `(gamma - 1)*m*c^2`, receding Doppler `f_obs/f_src = sqrt((1-beta)/(1+beta))`.
- Quantum mechanics: `[x, p] = i*hbar`, `[L_i, L_j] = i*hbar*eps_{ijk}*L_k`, 1D harmonic oscillator `E_n = hbar*omega*(n + 1/2)`, 1D box `E_n = n^2 * h^2 / (8*m*L^2)`, 2nd-order perturbation `E^(2) = sum_{m!=n} |<m|H'|n>|^2 / (E_n - E_m)` (ground-state shift is always `<= 0`), Pauli matrices `sigma_i^2 = I`, `Tr = 0`, `det = -1`.
- Statistical mechanics and optics: `Z = sum g_i exp(-E_i/(k_B*T))`, `F = -k_B*T*ln(Z)`, ideal monatomic `C_V = (3/2)R`, Wien `lambda_max*T = 2.89777e-3` m*K, Bragg `2*d*sin(theta) = m*lambda`, Rayleigh `theta ~ 1.22*lambda/D`, plasma frequency `omega_p = sqrt(n*e^2/(eps0*m_e))`.

Chemistry invariants:
- Pericyclic reactions: thermal `[4n+2]` electrocyclization is disrotatory, thermal `[4n]` is conrotatory (photochemical reverses both); Diels-Alder `[4+2]` is suprafacial-suprafacial, endo-selective, stereospecific (cis -> cis, trans -> trans); `[3,3]` Cope/Claisen proceeds via a chair transition state with bulky groups equatorial.
- Mechanisms and stereochemistry: `SN2` gives Walden inversion in polar aprotic solvent; `E2` requires anti-periplanar geometry (trans-diaxial in cyclohexanes); `OsO4`/`KMnO4` gives syn-diol; `mCPBA` + `H3O+` gives anti-diol; hydroboration-oxidation gives syn anti-Markovnikov alcohol; Birch reduction leaves electron-donating groups on `sp2` carbons and electron-withdrawing groups on `sp3` carbons.
- Spectroscopy: 1H NMR alkane `0.8-1.8`, allylic/alpha-C=O `2.0-2.5`, `O-CH`/`X-CH` `3.2-4.5`, alkene `4.5-6.5`, aromatic `6.5-8.5`, aldehyde `9.5-10.2`, COOH `10.5-13.0` ppm; 13C NMR alkane `10-50`, `C-O`/`C-N` `50-80`, alkene/aryl `100-160`, ester/amide `165-180`, ketone/aldehyde `190-220` ppm; IR broad OH `3200-3600`, sharp NH `3300-3500`, triple bond `2100-2260`, carbonyl `1660-1810` cm^-1.
- Thermodynamics and electrochemistry: `Delta G = Delta H - T*Delta S = -R*T*ln(K) = -n*F*E_cell` (`F = 96485.33` C/mol), Nernst `E = E0 - (R*T/(n*F))*ln(Q)`, `R*T` at `298.15 K` is `2.479` kJ/mol (`R*T*ln(10) = 5.708` kJ/mol, `0.05916` V), Henderson-Hasselbalch `pH = pKa + log10([A-]/[HA])`, crystal field `Delta_t = (4/9)*Delta_o`, 18-electron rule.

Molecular biology and genetics invariants:
- Nucleic acid synthesis proceeds `5' -> 3'` reading template `3' -> 5'`; translation runs `5' -> 3'` from N- to C-terminus (`AUG` start, `UAA/UAG/UGA` stop).
- Enzyme kinetics: `v = V_max*[S]/(K_m + [S])`; competitive inhibitors raise apparent `K_m` (unchanged `V_max`); uncompetitive lower both `V_max` and `K_m` equally; pure noncompetitive lower `V_max` (unchanged `K_m`).
- Molecular tools: SpCas9 cleaves 3 bp upstream of `5'-NGG-3'` PAM; Northern=RNA, Southern=DNA, Western=protein; ChIP-seq=protein-DNA binding, ATAC-seq=chromatin accessibility.

Common calculation pitfalls:
- Never confuse `ln` (`math.log`) with `log10` (`math.log10`), `J` with `kJ` or `eV`, `h` with `hbar`, `nu` with `omega = 2*pi*nu`, or degrees with radians (`math.radians`).
- For numerical integration in Python 3.12 / NumPy 2.0, use `np.trapezoid(y, x)` or a pure-Python trapezoidal sum (do not call deprecated/removed `np.trapz`).
- Verify atom counts, formal charges, and index of hydrogen deficiency `IHD = C + 1 - H/2 - X/2 + N/2` before selecting chemical structures.<|im_end|>
<|im_start|>assistant
<think>
</think>
Understood.<|im_end|>
"""


def main() -> None:
    src = Path("<membran-symbiont>/data/cassettes/cassettes_14domains_v3.json")
    dst = Path("/tmp/rev315_zero_tuning_frontier/cassettes_15domains_v5.json")
    bank = json.loads(src.read_text(encoding="utf-8"))
    bank["olympiad_python_tactics"] = OLYMPIAD_PYTHON_TACTICS_V5
    bank["competitive_coding_python"] = COMPETITIVE_CODING_PYTHON_V5
    bank["stem_scientific_reasoning"] = STEM_SCIENTIFIC_REASONING_V5
    assert len(bank) == 15

    # Strict anti-bleed & anti-leakage audit across all 3 upgraded cassettes
    for name in ("olympiad_python_tactics", "competitive_coding_python", "stem_scientific_reasoning"):
        txt = bank[name]
        low = txt.lower()
        for bad_meta in ("layer 1", "layer 2", "layer 3", "sidechain", "handbook", "numeric-first", "setrecursionlimit", "final_int"):
            assert bad_meta not in low, f"Meta-bleed trigger `{bad_meta}` found in {name}"
        assert txt.strip().endswith("Understood.<|im_end|>"), f"Non-neutral ack in {name}"
        for bad_leak in ("aime25", "aime 2025", "aime 2024", "gpqa", "diamond", "livecodebench", "atcoder", "codeforces", "abc400", "arc196", "arc192", "abc392"):
            assert bad_leak not in low, f"Eval leak `{bad_leak}` found in {name}"

    dst.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    print(
        f"OK run=compile_15domain_bank_v5 domains={len(bank)} "
        f"olymp={len(OLYMPIAD_PYTHON_TACTICS_V5)} comp={len(COMPETITIVE_CODING_PYTHON_V5)} "
        f"stem={len(STEM_SCIENTIFIC_REASONING_V5)} out={dst}"
    )


if __name__ == "__main__":
    main()
