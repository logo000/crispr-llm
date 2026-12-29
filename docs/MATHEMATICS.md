# Mathematical Foundations of Gradient-Free Activation Imprinting

## 1. Problem Formulation

Given a frozen language model $f_\theta$ with hidden dimension $d$ and no weight updates ($\Delta \theta = 0$), activation imprinting adds a gated, low-rank residual intervention $\Delta h \in \mathbb{R}^d$ at a chosen internal layer $\ell$ (typically post-attention or final pre-norm residual stream `l_out-L`):

$$h_\ell' = h_\ell + g(h_\ell) \cdot \Delta h(h_\ell)$$

where $g(h_\ell) \in \{0, 1\}$ (or a ramped scalar in $[0, 1.45]$) is a strict gate that guarantees **bit-exact zero drift** ($g(h_\ell) = 0 \implies h_\ell' \equiv h_\ell$) on all non-target inputs.

---

## 2. Closed-Form Nullspace Projection (Prose-Protected Solver)

To imprint $K$ target key-value associations $\{(k_i, v_i)\}_{i=1}^K$ without disturbing unrelated prose or control prompts with covariance matrix $C_{\text{prose}} = \frac{1}{M}\sum_{j=1}^M p_j p_j^\top$:

### A. Regularized Nullspace Least-Squares
We solve in closed form (via Cholesky decomposition, $< 1\text{ ms}$ core solve time):

$$W = V K^\top \left(K K^\top + \alpha C_{\text{prose}} + \lambda I\right)^{-1}$$

or equivalently by projecting keys into the orthogonal complement $P_{\text{null}} = I - U_r U_r^\top$ of the top-$r$ principal prose directions $U_r \in \mathbb{R}^{d \times r}$:

$$\tilde{k}_i = P_{\text{null}} k_i, \qquad \langle \tilde{k}_i, u_m \rangle = 0 \quad \forall m \in \{1,\dots,r\}$$

Empirically on LFM3-1.7B (`l_out-14`, `l_out-18`, $d = 2048$, $r = 128$ removed, $1920$ free dimensions), residual leakage is $\le 3.87 \times 10^{-16}$ (float64 machine precision).

### B. Suppress vs. Contrast Value Modes
At the output projection (lm_head $E \in \mathbb{R}^{|V| \times d}$), two value-vector constructions are used:
1. **Suppress Mode:** Suppresses an undesired token $t_{\text{bad}}$ (e.g., loop/capitulation token) via $v = -c \cdot e_{t_{\text{bad}}}$, projected orthogonal to protected syntax/control tokens (e.g., `<tool_call>`, `<|im_end|>`).
2. **Contrast Mode:** Pushes logit margin from $t_{\text{bad}}$ toward a target token $t_{\text{good}}$ via $v = c \cdot (e_{t_{\text{good}}} - e_{t_{\text{bad}}})$.

---

## 3. Dark-Space Scaling & Sub-Millisecond Selective Unlearning (`V42` / `V48` / `V50`)

For high-capacity fact storage ($N \in [500, 5000]$) in Qwen-3.5-4B:
- Keys are stored in the high-dimensional orthogonal complement of the top prose covariance subspace (**Dark-Space**).
- Because fact keys are mutually near-orthogonal and orthogonal to prose, capacity scales linearly into the thousands without perplexity degradation (`+0.0000` prose drift).
- **Selective Unlearning (`V50`):** Removing $1,000$ targeted facts out of $5,000$ reduces to a closed-form rank-downdate / subspace subtraction, completing in **$0.9398\text{ ms}$** with **$0.0$ drift** on the remaining $4,000$ facts and prose controls.

---

## 4. LFM3-1.7B `v8` Three-Organ Mathematics (`l_out-23`)

1. **`POS-L23 v2` (Task-Mode Gate):**
   - 5-competitor min-margin classifier on step-0 prompt representation.
   - Fires iff $\min_{c \in \text{comp}} (s_{\text{target}} - s_c) > \tau_{\text{pos}}$.
   - Achieved `30/30` `TO_SOLVE` and `0/10` `OTHER` (`100.0 %` precision) on 40 unseen families.
2. **`NEG-L23 v7` (Loop / Prose-Stall Suppressor):**
   - $K = 7$ prose-stall anchor vectors with end-of-think vector $u_{\text{et}}$ orthogonalized against `<tool_call>` and `<|im_end|>` to $\le 5.55 \times 10^{-16}$.
   - Gated by a coherent draft detector + `YES/NO` branch check, `post_draft_margin = 400`, `warmup = 2`, line-start lock (`!slot_line_has_non_ws`), `CD = 250t` structural rewrite cooldown, and 3-step ramp `[1.00, 1.25, 1.45]`.
3. **`TC-Guard v7` (Post-`</think>` Tool-Call Guard):**
   - 1-vector detector active strictly after `</think>` to prevent malformed `<tool_call>` collapse.
   - Fired `1/17` times on the exact broken task (`c_min = -0.101`) while remaining `0-ULP` silent on `16/16` normal tasks (`c_min in [-20.14, -8.65]`).
