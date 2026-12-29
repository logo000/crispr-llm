# M1 · Kapazitaetsschranke fuer Praegung unter Halte-Bedingung

**Stand 02.08.2026.** Aufgestellt und bewiesen in der Nacht vom 01. auf den
02.08.2026, numerisch geprueft, Literatur gegengesucht. Einordnung am Ende —
der tragende Beweisschritt ist klassisch, die Kapazitaetsaussage wurde nicht
gefunden.

---

## Frage

Eine Matrix `W ∈ R^(p×q)` soll so geaendert werden, dass sie an `n` Stellen
neue Werte liefert (Praegung) und an `m` anderen Stellen ihre alten Werte
behaelt (Halten). Wie viele Praegungen sind hoechstens moeglich?

## Bezeichnungen

| | |
|---|---|
| `W ∈ R^(p×q)` | die Matrix |
| `K ∈ R^(q×n)` | Praegeschluessel, spaltenweise |
| `V ∈ R^(p×n)` | verlangte Werte |
| `K_f ∈ R^(q×m)` | Halte-Schluessel (dort soll `W·k` unveraendert bleiben) |
| `R := V − W·K` | der verlangte Zuwachs |
| `P := I_q − K_f·K_f⁺` | Projektor auf das orthogonale Komplement von `span(K_f)` |
| `r_f := rang(K_f)` | |

Gesucht ist `ΔW` mit `ΔW·K = R` **und** `ΔW·K_f = 0`.

---

## Lemma

`ΔW·K_f = 0` ⟺ `ΔW = ΔW·P`.

*Beweis.* `ΔW·K_f = 0` ⟺ `span(K_f) ⊆ ker(ΔW)` ⟺ `ΔW·(I−P) = 0`, denn
`span(I−P) = span(K_f)`. ∎

## Satz M1 (Existenz)

Aequivalent sind:

1. Es gibt ein `ΔW` mit `ΔW·K = R` und `ΔW·K_f = 0`.
2. `ker(P·K) ⊆ ker(R)`
3. `R·(P·K)⁺·(P·K) = R`
4. `rang([P·K ; R]) = rang(P·K)`
5. Fuer jedes `c ∈ R^n` mit `K·c ∈ span(K_f)` gilt `R·c = 0`.

*Beweis.* Nach dem Lemma hat jedes zulaessige `ΔW` die Form `Y·P`, und
umgekehrt ist jedes `Y·P` zulaessig. Damit ist (1) gleichwertig zu: es gibt
`Y` mit `Y·(P·K) = R`. Fuer `X·A = B` ist die Loesbarkeit genau
`B·A⁺·A = B` bzw. `ker A ⊆ ker B` (Penrose 1955). Mit `A = P·K`, `B = R`
folgen (2), (3), (4). Aussage (5) ist dasselbe, ausgeschrieben ueber
`ker(P·K) = { c : K·c ∈ span(K_f) }`. ∎

## Korollar (Spann-Schnitt)

Hat `K` vollen Spaltenrang, so ist mit `T(K·c) := R·c`

> **loesbar ⟺ `T` verschwindet auf `span(K) ∩ span(K_f)`.**

Insbesondere: ist der Schnitt trivial, so ist es fuer **jedes** `V` loesbar.
Ein nichttrivialer Schnitt macht es **nicht** automatisch unloesbar — nur dann,
wenn dort etwas anderes verlangt wird als das Vorhandene.

## Loesung minimaler Norm

> `ΔW* = R·(P·K)⁺`

Diese erfuellt `ΔW*·K_f = 0` von selbst; die Halte-Bedingung kostet also
nichts, sie ist keine echte Einschraenkung des Minimierungsproblems.

---

## ★ Die Kapazitaet

> **`n_max = q − rang(K_f)`**

*Beweis.* `rang(P·K) ≤ rang(P) = q − r_f` fuer jedes `K`. Ist `n > q − r_f`,
so ist `ker(P·K) ≠ {0}`; waehle `c ≠ 0` darin und `V` mit `R·c ≠ 0` — dann ist
(5) verletzt. Fuer `n ≤ q − r_f` erreicht ein generisches `K` den vollen Rang
`n`. ∎

**Scharf.** Numerisch trat der erste unloesbare Fall exakt bei
`n = q − r_f + 1` ein.

**Folge.** Ein Halte-Satz, dessen Schluessel den Eingangsraum ausfuellen
(`rang(K_f) → q`), macht Praegen nicht schwer, sondern **unmoeglich**.

## ★ Die eigentlich zu ueberwachende Groesse

Sind die Singulaerwerte von `P·K` die **Sinus der Hauptwinkel** `θ_i` zwischen
`span(K)` und `span(K_f)`, so gilt

> **`‖ΔW*‖_F ≤ ‖R‖_F / sin θ_min`**

Ein Schluessel, der sich dem Halte-Raum naehert, bleibt formal loesbar, aber
die noetige Aenderung waechst wie `1/sin θ`. **Nicht die Anzahl `n` ist die
kritische Groesse, sondern `σ_min(P·K) = sin θ_min`.**

---

## Numerische Pruefung

Skript: Scratchpad `m1_probe.py`. `RLIMIT_DATA` 8 GiB, ein Prozess.

| Probe | Ergebnis |
|---|---|
| `q=20, r_f=5, n=15 = q−r_f`, 3 Ziehungen | Residuum `9e-14 … 2e-13` |
| `n=16 > Schranke` | unloesbar, Residuum 3,4 / 6,4 / 5,4 |
| Sweep `n = 1…20` | erster unloesbarer Fall bei **`n = 16 = q − r_f + 1`** |
| Schluessel in `span(K_f)`, `V` beliebig | unloesbar, Kriterium (4) sagt es voraus |
| derselbe Fall, `V` vertraeglich | loesbar (`2,8e-14`) — Schnitt ≠ 0 ist nicht hinreichend |
| `σ(P·K)` gegen `sin(Hauptwinkel)` | max. Abweichung **`5,6e-16`** |
| `‖ΔW‖` gegen `‖R‖/sin θ`, `θ → 0` | Verhaeltnis `0,995 → 1,000000` bei `sin θ = 1e-4` |
| 300 Zufallsfaelle, auch entartet | Kriterium ↔ tatsaechliche Loesbarkeit: **0/300 Abweichungen** |

⚠ **Implementierungsfalle:** `pinv` mit Standard-Toleranz schneidet den exakt
verschwindenden Singulaerwert von `P·K` nicht ab und verstaerkt ihn um `1e16`.
Die Toleranz muss mit dem Rangtest identisch gesetzt werden, sonst liefert die
Formel bei nichttrivialem Schnitt Muell statt eines Fehlers.

---

## Einordnung, ohne Beschoenigung

* **Klassisch:** die Loesbarkeitsbedingung `B·A⁺·A = B` ist Penrose 1955.
  Kein neues Resultat.
* **Bekannt:** die Anwendung — Update auf den Nullraum der zu erhaltenden
  Schluessel projizieren — ist AlphaEdit (arXiv:2410.02355, ICLR 2025). Dort
  wird nur die Hinrichtung bewiesen („`P·K_f = 0` ⟹ Erhaltenes bleibt"),
  nicht das Existenzkriterium und nicht die Kapazitaet. Die
  Reproduzierbarkeitsstudie (arXiv:2606.26783) stellt fest, der Schutz sei
  „bounded rather than unconditional" — ohne die Schranke zu benennen.
* **Nicht gefunden:** die scharfe Kapazitaet `n_max = q − rang(K_f)` samt
  Schaerfebeweis, und die Aussage, dass `sin θ_min` die zu ueberwachende
  Groesse ist.

**★ Das heisst NICHT, dass es neu ist.** Gesucht hat ein Agent, gefunden hat er
die Nachbararbeiten. Nicht-Finden ist schwacher Beleg.

**Und es veraendert nichts an der Lage des Projekts.** Der Satz sagt, wie viele
Praegungen in eine Matrix passen — nicht, ob das Verfahren etwas kann.
