# Figure specification for Section 6 (Proposed Framework)

For the figure-maker. Four figures, to be drawn in TikZ and included from `sections/03-method.tex` under the labels
`fig:arch`, `fig:pathways`, `fig:memory`, `fig:protocol`. Every box, arrow and number below is taken from
`03-architecture-spec.md` (code-checked) and matches the text of `sections/03-method.tex`. Draw nothing that is not listed.
Items marked **(to be confirmed)** must be drawn with the stated placeholder and a `% TODO(verify)` comment in the TikZ source.

Note on numbering: `04-outline.md` plans five method/protocol figures (its Fig. 4 = meta-training versus deployment, Fig. 5 =
evaluation protocol). The step-2 brief asks for four, so Figure 4 here merges the outline's Figs. 4 and 5. If the lead keeps
five, split Figure 4 at the boundary between panels (b) and (c).

---

## 0. Common conventions (all four figures)

**Size and type**

| Item | Value |
|---|---|
| Output | vector PDF from TikZ (`standalone`, `border=2pt`), one file per figure: `fig_arch.pdf`, `fig_pathways.pdf`, `fig_memory.pdf`, `fig_protocol.pdf` |
| Widths | double column 190 mm; single column 90 mm (Elsevier) |
| Font | sans-serif (`\sffamily`), labels 8 pt, dimension annotations 7 pt, panel letters 9 pt bold; maths in the document's maths font |
| Line widths | box outline 0.5 pt; activation arrow 0.6 pt; learning-signal arrow 0.6 pt dashed; agent boundary 0.8 pt |
| Arrow tips | `Stealth[length=1.8mm]` |
| Corners | layer boxes: rounded 1.5 pt; memory stores: rectangle with a double left edge (or `cylinder`, aspect 0.2); operators (sum, sample): circle, diameter 5 mm |
| Grid | all boxes on a 5 mm grid; minimum box height 8 mm; minimum gap between boxes 5 mm |

**Colour and line code (identical in every figure; give a legend strip at the bottom of Figs. 1 and 2)**

| Meaning | Fill | Outline |
|---|---|---|
| Gradient-trained, **frozen at deployment** in the suite experiment | grey, `black!12` | black, solid |
| Gradient-trained, **plastic at deployment** | orange, `orange!35` | `orange!80!black`, solid |
| **Non-parametric memory** (no gradient) | blue, `blue!12` | `blue!70!black`, solid |
| Non-gradient adaptive statistic / rule (head switching, arbiter, running statistics) | white | black, dotted 0.5 pt |
| **Optional / experiment-specific** module | its own fill | **dashed** outline, plus a tag |
| Input / output quantity | no box, plain label | — |

Tags: a 3.5 mm filled circle at the top-right corner of a box, white letter on dark grey: **S** (task suite), **B** (public
benchmarks), **M** (repeated matches), **F** (few-shot). A box without a tag is present in all experiments.

**Arrows**

| Style | Meaning |
|---|---|
| solid black | activation / data at step $t$ |
| solid black with a small loop | recurrence ($h_{t-1}\to h_t$) |
| dashed `red!70!black` | learning signal (gradient or error) |
| dotted black | non-gradient write to a memory or statistic |
| solid `blue!70!black` | read from a non-parametric memory that changes the action |

**Forbidden:** flowchart diamonds, code identifiers, the words "brain", "mind", "eye", "thought", "world model"; any arrow from
the auxiliary heads to the action; any arrow from the executed action $\tilde a_t$ back into the agent.

---

## Figure 1. Overall architecture with dimensions (`fig:arch`, double column, 190 mm × about 95 mm)

**Purpose.** One forward step of the agent, with layer dimensions for the suite configuration, the skip pathway, and the
position of each optional module. Left-to-right data flow.

### Layout (x from left, in mm; y centre lines: main row y = 0, skip row y = +25, auxiliary row y = −25, memory row y = −45)

A thick rounded rectangle, the **agent boundary** (0.8 pt, `black!60`, label "agent: parameters $\theta$" at its top-left
inside), spans x = 28 to 150, y = −35 to +38. Everything listed "inside" lies within it; the failure memory and the environment
lie **outside** it.

| # | Element | Position | Style | Text in box | Dimension annotation |
|---|---|---|---|---|---|
| 1 | Observation | x = 5, y = 0 | plain label | $x_t$ | below: "$n_i = 24$" |
| 2 | Previous action | x = 5, y = −12 | plain label | $a_{t-1}$ | below: "$n_o = 3$" |
| 3 | Encoder $\phi$ | x = 18, y = +14 (above the main row, outside the agent boundary, on a branch from the image input) | green-free: use grey fill, **dashed** outline, tag **F** | "conv $3{\times}3$, $C_1$, ReLU, pool $2{\times}2$" over "conv $3{\times}3$, $C_2$, ReLU" (two stacked sub-boxes) | right: "$49\,C_2$ features ($14{\times}14$ input)" |
| 4 | Concatenation | x = 34, y = −6 | circle operator | "$[\cdot,\cdot]$" | right: "$u_t$, 27" |
| 5 | GRU | x = 58, y = −6, width 30 mm, height 22 mm | grey fill, solid | "GRU" and below "$\rho_t, z_t, n_t$" | below: "$H = 64$; $W_x\;192{\times}27$, $U_h\;192{\times}64$; 17,728" |
| 6 | Recurrence loop | from GRU right edge, up and back to GRU top | solid arrow with loop | "$h_{t-1}$" | — |
| 7 | Policy heads | x = 98, y = +4, a stack of four offset boxes (2 mm offsets), width 22 mm | grey fill, solid; front box = active head | "$W_\mu^{(c)}, b_\mu^{(c)}$" ; small "$E = 4$" | below: "$3{\times}64$ each; 780" |
| 8 | Head selector | x = 98, y = +20, width 22 mm, height 7 mm | white, dotted outline, tag **S** | "head selection $c_t$" | above: "reward predictors, 100 weights per head" |
| 9 | Slow direct map | x = 70, y = +30, width 16 mm | grey fill, solid | "$S^{(c)}$" | above: "$24{\times}3$ per head; 288" |
| 10 | Fast direct map | x = 90, y = +30, width 16 mm | **orange** fill, solid | "$F^{(c)}$" | above: "$24{\times}3$ per head; 288" |
| 11 | Sum node (mean) | x = 118, y = +4 | circle operator | "$+$" | right, above arrow: "$\mu_t$" |
| 12 | Sampling node | x = 132, y = +4 | circle operator, slightly larger (7 mm) | "$\tanh(\mu_t + s_t\xi_t)$" written below the node, not inside | above: "$s_t=\sigma_0\kappa_n(1+\kappa_a\alpha_t)$" |
| 13 | Value head | x = 98, y = −12, width 22 mm | grey fill, solid | "$w_v, s_v, b_v$" | right: "$V_t$; 89" |
| 14 | Auxiliary hidden layer | x = 98, y = −26, width 22 mm | grey fill at 50 % opacity (lighter), solid thin | "$\zeta_t$, tanh" | below: "$Z = 32$" |
| 15 | Auxiliary outputs | x = 128, y = −26 | three plain labels stacked | "$\widehat{\Delta x}_t$", "$\hat r_t$", "$\hat e_t$" | bracket to the right labelled "auxiliary losses only; 4,709" |
| 16 | Action out of the agent | x = 150 (on the boundary), y = +4 | plain label | "$a_t$" | — |
| 17 | Failure memory | x = 163, y = +4, width 18 mm, height 14 mm, **outside the agent boundary** | **blue** fill, **dashed** outline, tag **S** | "failure memory" over "$65{,}536 \times 8$ scores" | below: "action filter, Eq. (fmem)" |
| 18 | Executed action | x = 182, y = +4 | plain label | "$\tilde a_t$" then an arrow into a small box "environment" at x = 186, y = −10 | — |
| 19 | External drive input | x = 132, y = −10 (directly below the sampling node) | small blue triangle or half-circle port | "external drive $d_o$" | — |
| 20 | Skill library | x = 118, y = −45 | **blue** fill, **dashed** outline, tag **M** | "skill library" | — |
| 21 | Retrieval memory | x = 142, y = −45 | **blue** fill, **dashed** outline, tag **F** | "retrieval memory" | — |

### Arrows

| From → to | Style | Label |
|---|---|---|
| $x_t$ → concatenation | solid | — |
| $a_{t-1}$ → concatenation | solid | — |
| concatenation → GRU | solid | "$u_t$" |
| GRU → policy heads | solid | "$h_t$" |
| GRU → value head | solid | — |
| GRU → auxiliary hidden layer | solid, thin (0.4 pt), grey | "$[h_t, a_t]$" (the $a_t$ part comes by a thin grey arrow from the sampling node's output down to the auxiliary layer) |
| auxiliary hidden layer → three auxiliary outputs | solid, thin, grey | — |
| GRU (and action) → auxiliary outputs directly (linear skip $W_p$, $w_r$) | one thin grey arrow passing under box 14 | — |
| $x_t$ → $S$ and $x_t$ → $F$ (one line leaving $x_t$ upward at x = 12, running along y = +30, branching into both boxes) | solid | "skip (observation only)" |
| $S$ → sum node, $F$ → sum node | solid; the $F$ arrow in orange | — |
| policy heads → sum node | solid | — |
| $x_t$ → value head (via $s_v$) | solid thin, routed below the GRU | — |
| head selector → policy heads | dotted | "$c_t$" |
| sum node → sampling node | solid | "$\mu_t$" |
| sampling node → $a_t$ | solid | — |
| $a_t$ → failure memory → $\tilde a_t$ → environment | solid; the segment through the failure memory in blue | — |
| $x_t$ → failure memory (key) | solid thin, routed **outside and above** the agent boundary | "key: quantised $x_t$" |
| $a_t$ → back to input as $a_{t-1}$ (next step) | solid thin, leaving **before** the failure memory (from x = 150), routed along the bottom outside the boundary to element 2 | "own sample, not $\tilde a_t$" |
| skill library → external drive port | blue solid | — |
| retrieval memory → external drive port | blue solid | — |
| encoder $\phi$ → retrieval memory | solid thin, routed outside the boundary along the bottom | "key $\phi(x_t)$" |
| retrieval memory → encoder | **dashed red** | "retrieval error" |

No gradient arrows are drawn in Figure 1 other than the last one; the update pathways are Figure 2.

### Annotations

- Under the agent boundary, right-aligned: "$P = 23{,}882$ gradient-trained parameters (suite configuration)".
- Legend strip under the figure: the four fills, the dashed-outline rule, the four tags.

### Caption

> **Fig. 1.** Architecture of the agent, with dimensions for the task-suite configuration ($n_i{=}24$, $n_o{=}3$, $H{=}64$,
> $Z{=}32$, $E{=}4$). A GRU receives the observation and the agent's previous action; its state feeds the policy heads, the
> value head and the auxiliary prediction heads, which contribute losses only. A linear skip pathway from the observation to the
> policy mean consists of a slow map $S$ and a fast map $F$. Grey: gradient-trained and frozen at deployment; orange: plastic at
> deployment; blue: non-parametric memory. Dashed modules are experiment-specific (S: task suite; M: repeated matches; F:
> few-shot retrieval). The failure memory lies outside the agent: it modifies the executed action $\tilde a_t$, while the
> agent's recurrent input and its update use its own sample $a_t$.

### Checks before delivery

1. 17,728 + 780 + 288 + 288 + 89 + 4,709 = 23,882.
2. The failure memory is outside the agent boundary and no arrow returns from $\tilde a_t$ to the agent.
3. The auxiliary outputs have no arrow to the sum node, the sampling node or the action.
4. The encoder is tagged F only and feeds only the retrieval memory (not the GRU) in this figure.
5. Skill library and retrieval memory touch the agent only at the external-drive port.

---

## Figure 2. Fast/slow parameters and deployment-time update pathways (`fig:pathways`, double column, 190 mm × about 80 mm; three panels)

**Purpose.** Which parameters change in which phase, how the update reaches them, and where consolidation acts.

### Panel (a) "Parameter groups and their status" (left, 70 mm wide)

A horizontal table-like block diagram: seven rows, three columns. Row height 7 mm. Column 1 = group name and count; column 2 =
status in **meta-training**; column 3 = status at **deployment (suite experiment)**. Each status cell is a filled rectangle:
orange = receives a non-zero step; grey = frozen; white with a diagonal hatch = not trained in that phase.

| Row | Group (count) | Meta-training | Deployment (suite) |
|---|---|---|---|
| 1 | GRU $W_x, U_h, b, b_{nh}$ (17,728) | orange, "$\eta$" | grey; a narrow orange sliver at the left end labelled "$\le 960$ unfrozen input weights, step $\eta\kappa_u$" |
| 2 | Policy heads $W_\mu, b_\mu$ (780) | orange, "$\eta$; $\eta\kappa_f$ (biases)" | grey |
| 3 | Slow direct maps $S$ (288) | hatched, "not trained" | grey |
| 4 | Fast direct maps $F$ (288) | hatched, "disabled" | **orange**, "$\eta\kappa_f\kappa_F$" |
| 5 | Value head $w_v, s_v, b_v$ (89) | orange | grey |
| 6 | Auxiliary heads and $\zeta$ layer (4,709) | orange, "$\eta\kappa_m$" | grey |
| 7 | (separator line, then) Non-gradient state: head predictors, running statistics, $h_t$ | white, dotted outline, "adapts" | white, dotted outline, "adapts" |

Width of the row-1 sliver: proportional, 960/17,728 ≈ 5.4 % of the cell width. Below the table: a single horizontal stacked bar,
60 mm long, showing the 23,882 parameters to scale: grey 22,634 (94.8 %), orange 288 (1.2 %) and orange-hatched "≤ 960" (4.0 %),
with the label "plastic at deployment: 288 + ≤ 960 of 23,882".

### Panel (b) "Update pathway at deployment" (centre, 70 mm wide)

A reduced copy of Fig. 1's main row, boxes only (no dimensions): $x_t$ → GRU (grey) → policy head (grey) → sum → sample → $a_t$;
skip boxes $S$ (grey) and $F$ (orange) above; value head (grey) below. Additions:

| Element | Position | Style | Text |
|---|---|---|---|
| Window | a row of 8 small squares under the GRU, with an ellipsis, bracketed | white, solid thin | "window, $T = 48$ steps" |
| Loss node | right of the sample node, below | circle operator | "$\mathcal L$" with a side note "clipped surrogate + saturation penalty; $\hat A_j$ from the frozen $V$" |
| Unfrozen input columns | a narrow orange vertical stripe at the left edge of the GRU box | orange | "flagged columns of $W_x$" |
| Schedule tag | top-right | plain | "one Adam step every $K_u$ steps and at episode end" |

Arrows:

| From → to | Style | Label |
|---|---|---|
| loss node → sum node ($\partial\mathcal L/\partial\mu$) | dashed red | — |
| sum node → $F$ | dashed red, **thick (0.9 pt)** | "applied" |
| sum node → policy head → GRU → the orange stripe | dashed red, thick only on the last segment into the stripe | "BPTT through the window; applied to flagged columns only" |
| sum node → $S$; into the policy head box; into the grey part of the GRU; into the value head | dashed red, **thin (0.3 pt), ending in a short bar (`-|`)** instead of an arrow tip | one shared label: "computed, not applied (frozen)" |
| value head → loss node | solid thin | "$V_j$ (frozen)" |
| after-update arrow: from the window back up to the GRU state | solid, curved, labelled | "state recomputed with the new parameters" |

### Panel (c) "Fast-to-slow consolidation" (right, 45 mm wide)

Two boxes side by side, $F$ (orange) and $S$ (grey), with a third small white dotted box $\omega$ below $S$.

| From → to | Style | Label |
|---|---|---|
| $F$ → $S$ | solid, 0.8 pt | "$\tau_c = \kappa F/(1+c_\omega\omega)$" |
| $S$ → $\omega$ | dotted | "$\omega \mathrel{+}= \lvert\tau_c\rvert + \lvert\Delta S\rvert$" |
| $\omega$ → the $F\to S$ arrow and to $S$'s own step | dotted, ending in a bar (inhibition) | "stiffness lowers transfer and step" |

Under the two boxes: "$S + F$ unchanged by the transfer". Across the whole panel, a diagonal light-grey stamp in a rounded
frame: "**inactive when slow parameters are frozen** (suite and few-shot experiments)". Small footnote in the panel: "available
when all parameters are trained (matches) **(to be confirmed)**".

### Caption

> **Fig. 2.** Parameter groups and update pathways. (a) Status of each gradient-trained group in meta-training and at deployment
> in the task-suite experiment; only the fast maps (288 weights) and at most 960 selectively unfrozen input weights receive a
> non-zero step during an evaluated lifetime. (b) The online update at deployment: gradients (dashed) are computed for all
> parameters by backpropagation through the 48-step window but are applied only to the orange groups; the value head that
> supplies the advantages is frozen, and after each update the recurrent state is recomputed with the new parameters.
> (c) Fast-to-slow consolidation with per-element stiffness $\omega$; the transfer is zero whenever the slow parameters are
> frozen.

### Checks before delivery

1. Row counts sum to 23,882; 22,634 + 288 + 960 = 23,882.
2. $S$ is grey in both phases (hatched in meta-training); it is never orange in this figure.
3. No gradient arrow reaches the failure memory (it does not appear in this figure at all).
4. The value head is grey at deployment.

---

## Figure 3. Memory modules (`fig:memory`, double column, 190 mm × about 85 mm; three panels of equal width)

**Purpose.** For each non-parametric memory: write trigger, encoding, stored content, read operation, and effect on the action.
Every panel uses the same four-stage horizontal pipeline, so that the three can be compared at a glance:

`encode (key)` → `store` → `retrieve` → `effect on action`

Stage boxes are 22 mm × 12 mm, blue fill, on y = 0; the **write trigger** sits above the store (y = +20, white box, dotted
arrow down into the store); the **effect** stage is drawn at the right with the relevant piece of the agent. Each panel has a
tag (S, M, F) at its top-right and a title in 9 pt bold.

### Panel (a) "Failure memory (S): action filter outside the learner"

Draw a vertical thick grey line (0.8 pt, `black!60`) at the left third of the panel labelled "agent boundary"; the agent is a
single grey box "agent (policy, update)" to the **left** of the line; **all four pipeline stages are to the right of the line**.

| Stage | Text in box | Annotation |
|---|---|---|
| Encode | "quantise: $\mathrm{round}(5x_i)$, hash" | below: "reward-echo dimensions excluded; step 0.2" |
| Store | "direct-mapped table, $M = 65{,}536$ slots" over "8 sector scores $\sigma_{k,c}$ per slot" | below: "cleared each lifetime; collisions evict" |
| Retrieve | "$p = \sum_c \sigma_{k,c}\,d_c$" | below: small 8-sector compass rose (eight 45° wedges, two wedges shaded darker to indicate negative scores, an arrow $p$ pointing away from them) |
| Effect | "$\tilde a_{0:2} = \mathrm{clip}(a_{0:2} + k_f \tanh\lVert p\rVert\, p/\lVert p\rVert)$" | below: "$k_f = 1.5$; first two action dimensions" |

Write triggers (two white boxes above the store, dotted arrows into it):

- "no change: all keyed $x_i$ exactly equal after an action with magnitude > 0.2 → score − 1"
- "negative reward $r$: last (slot, sector) pairs − $\lvert r\rvert \lambda_f^{\,j}$, $\lambda_f = 0.7$, about 13 steps"

Arrows:

| From → to | Style | Label |
|---|---|---|
| agent → Effect stage | solid, crossing the boundary line | "$a_t$" |
| Effect stage → "environment" (plain label at far right) | solid blue | "$\tilde a_t$" |
| environment → Encode | solid thin | "$x_t$" |
| environment → write-trigger boxes | solid thin | "$x_{t+1}, r_t$" |
| agent output $a_t$ → looping back to the agent box, **entirely on the left of the boundary line** | solid | "window, $a_{t-1}$ input and gradient use $a_t$" |
| a struck-through dashed red arrow from the Effect stage toward the agent (a dashed red line with a red cross on it) | dashed red + cross | "no gradient, no feedback of $\tilde a_t$" |

### Panel (b) "Skill library (M)"

| Stage | Text in box | Annotation |
|---|---|---|
| Encode | "situation cluster: nearest centre, $d(x,c)$" | below: "≤ 16 clusters; new cluster if $d > 0.5$ (after 64 steps)" |
| Store | "skills: 1–2 action tokens" over "running mean and variance of $G$" | below: "≤ 8 skills per cluster; statistics also for unassisted action" |
| Retrieve | "posterior sampling: draw $\mathcal N(\text{mean}, \text{s.e.}^2)$ per option, take the maximum" | below: "probability 0.1: act unassisted" |
| Effect | small agent box with the external-drive port (as in Fig. 1): "external drive → $a_t$" | below: "the network learns from the imposed action as its own sample" |

Write trigger (above the store): "unassisted sequence with $G$ above the unassisted mean and above the best skill mean + 0.5
s.d. → admitted" and a second dotted arrow "every execution → update statistics of $G$". Above the store, small formula:
"$G$ = mean reward during the sequence + $\sum_{i=1}^{3} 0.5^i\, r_{\text{end}+i}$".

A side element at the right edge of the store: a blue double arrow to a small disk icon labelled "persists across lifetimes
(persistent arm) / cleared (reset arm)".

Three optional side arrows, each **thin, grey, dashed outline boxes** hanging below the pipeline, labelled "evaluated as
separate arms; definitions in the supplement **(constants to be confirmed)**":

- "growth: split a cluster along an outcome-correlated observation dimension" → dotted arrow to Encode;
- "failure attribution: split, or lower a skill's selection value" → dotted arrow to Store;
- "offline consolidation: imitation steps towards highest-mean skills" → **dashed red** arrow from Store to the agent box
  (this is the only gradient arrow in panel b).

### Panel (c) "Retrieval memory and encoder (F)"

| Stage | Text in box | Annotation |
|---|---|---|
| Encode | "encoder $\phi$: conv–pool–conv" (grey fill, dashed outline, since it is a trained network, not a memory) | below: "$49\,C_2$ features" |
| Store | "entries (key, label, trust)" | below: "capacity 64 (128 for 20-way)" |
| Retrieve | "nearest entries vote: trust / distance" | below: "squared Euclidean distance in key space" |
| Effect | small agent box with the external-drive port: "recalled label → $a_t$" | below: "recurrent network frozen at random initialisation, $\eta = 0$" |

Write trigger (above the store): "label reveal → write (key, label)"; second dotted arrow: "contradicted identical key → trust
halved"; small note "full: replace least trusted, then oldest".

Learning-signal construction (below the pipeline): three small squares in a row labelled "$q$" (query), "$e^+$" (nearest entry
with the revealed label), "$e^-$" (entry that determined the recall), each with a thin solid arrow up into the encoder
(three passes through $\phi$), then a loss box "$\mathcal L_\phi = d^+/(d^+ + d^-)$".

| From → to | Style | Label |
|---|---|---|
| Retrieve → loss box | dotted | "after an incorrect recall" |
| loss box → encoder | **dashed red** | "one Adam step, filters only" |
| encoder → Store | dotted | "all stored keys recomputed" |
| a struck-through dashed red arrow from the agent box to the encoder | dashed red + cross | "no actor-critic gradient" |

### Caption

> **Fig. 3.** The three experience-driven memory modules, each shown as key encoding, stored content, retrieval and effect on
> the action, with write conditions above. (a) Failure memory (task suite): a lifetime-local table of negative evidence per
> quantised observation and action sector that offsets the executed action; it lies outside the agent, which neither observes
> the modified action nor receives a gradient from it. (b) Skill library (repeated matches): open-loop action sequences per
> situation cluster with outcome statistics, selected by posterior sampling and imposed through the external-drive input; the
> library can persist across lifetimes. (c) Retrieval memory (few-shot): labelled keys read by nearest neighbour; the
> convolutional encoder that produces the keys is trained only from the memory's retrieval errors. Dashed red arrows are
> learning signals; no module is trained by the actor-critic gradient.

### Checks before delivery

1. In (a) every pipeline stage is on the environment side of the agent boundary.
2. In (a) the trace annotation reads "about 13 steps", not 32.
3. In (b) the only dashed red arrow is offline consolidation and it sits in the optional group.
4. In (c) the encoder receives exactly one learning signal, from the loss box.
5. No panel shows two modules interacting with each other: no experiment combines them.

---

## Figure 4. Protocol: meta-training → deployment → evaluation (`fig:protocol`, double column, 190 mm × about 100 mm; three panels)

**Purpose.** Separate the three phases, show what is shared and what is local in meta-training, show the three adaptation lanes
during a deployment lifetime, and show which task families and seeds are development data and which are held out.

### Top band "Task families" (full width, 14 mm high)

A row of family tiles (each 9 mm × 7 mm, 1 mm gaps), grouped by bracket from left to right:

| Group | Tiles | Fill | Bracket label |
|---|---|---|---|
| Meta-training $\mathcal F_{\text{train}}$ | 11 tiles; the 11th drawn three tiles wide in outline to indicate weight 3, labelled "paired association, weight 3" | `black!12` | "meta-training families (11)" |
| Validation $\mathcal F_{\text{val}}$ | an inner bracket over a subset of the 11 tiles **(number of tiles to be confirmed; draw the bracket over 3 tiles with a `% TODO(verify)`)** | same fill, thick outline | "validation: hyperparameter search" |
| Held-out $\mathcal F_{\text{test}}$ | 10 tiles | `green!25` | "held-out families (10): never sampled in meta-training; visible to the authors during development" |
| Blind | 8 tiles | white, dashed outline, a small padlock glyph (or the word "sealed") | "blind families (8): sealed before evaluation; pending" |

A vertical double line separates the meta-training group from the held-out and blind groups, labelled "no instance crosses this
line". Family names are **not** printed on the tiles (they are in Table 4).

### Panel (a) "Meta-training" (left, 60 mm wide, below the meta-training tiles)

| Element | Style | Text |
|---|---|---|
| A stack of agent lanes: 4 horizontal lanes drawn, with a vertical ellipsis, bracket "$N = 128$ agents" | each lane a thin grey strip, 4 mm high | lane labels "agent 1 … agent $N$"; each lane starts with a small tile coloured as a meta-training family: "own task instance" |
| Online-update ticks | short red dashed ticks along every lane, evenly spaced | legend: "online update (all trained parameters)" |
| Averaging bars | vertical grey bars crossing **all** lanes at regular intervals (every fourth tick position) | top label: "every 4 steps: average $\theta_{\text{slow}}$, both Adam moments, head predictors" |
| Local-state note | a brace at the left of the lanes | "local to each agent: $h_t$, window, running statistics, $\omega$, fast maps (disabled)" |
| Segment markers | thin vertical dotted lines at two places with "new task instance" | bottom label: "200 segments × 3,000 steps = 76.8 M steps" |
| Negative statement | plain text under the panel | "no outer objective; no gradient through the within-lifetime updates" |
| Output | a grey box at the right end | "$\theta_{\text{slow}}$" with an arrow leaving to panel (b) |

Small side box under the output, white with dotted outline: "one independent meta-training run = one seed; unit of replication".
Draw three faint copies of the output box behind it with "× 10 independent runs".

### Panel (b) "Deployment lifetime on a held-out family" (centre, 80 mm wide, below the held-out tiles)

Input at left: the grey "$\theta_{\text{slow}}$ (frozen)" box from panel (a), and a green tile "task instance $\tau \sim p(\tau \mid f)$,
$f \in \mathcal F_{\text{test}}$". A horizontal time axis "$t = 1 \dots L$, $L = 12{,}000$" with trial boundaries as short
vertical tick marks along the axis ("trials"). Above the axis, three parallel lanes, each 6 mm high, labelled at the left:

| Lane | Fill | Content drawn along the lane | Right-hand label |
|---|---|---|---|
| (i) Recurrent state $h_t$ | grey | a continuous wavy line; small discontinuity marks aligned with the ticks of lane (ii) | "recomputed after each update" |
| (ii) Parameters | orange | ticks every $K_u$ steps ("one Adam step"); the lane's label reads "fast maps $F$ (288) + unfrozen inputs (≤ 960)" | "all other parameters frozen" |
| (iii) Memory | blue, dashed outline, tag S | irregular dots = writes; label "failure memory (optional)" | "outside the agent" |

Below the axis: a thin dotted lane "arbiter: configuration A / B in blocks of 256 steps" drawn as alternating A/B cells, tag S.

Under the whole panel: a wide brace spanning the entire time axis, labelled "**evaluation = the whole lifetime**: trials-to-criterion
efficiency averaged over problems; the agent samples with exploration noise throughout". There must be **no** separate
"adaptation" and "test" segments on the axis.

### Panel (c) "Evaluation design" (right, 45 mm wide)

A small matrix diagram and a comparison strip.

| Element | Text |
|---|---|
| Replication stack | three nested brackets: "independent meta-training runs (10)" × "held-out families (10)" × "lifetimes per family and seed set" |
| Seed sets | three small labelled boxes in a row: "development seeds" (`black!12`), "benchmark seed set" (white), "fresh seed sets" (`green!25`); an arrow from "development" to "method design and hyperparameter search", and from "fresh" to "confirmatory result" |
| Pre-registration sequence | three chevrons left to right: "decision rule written" → "runs" → "outcome read" |
| Baseline strip | a grey bar of the same length as the meta-training bar in panel (a), labelled "baselines: equal training experience (76.8 M steps)"; then a short bar labelled "scored with deterministic actions, no adaptation"; directly beneath, the agent's bar ending in the orange/blue lanes icon, labelled "agent: adapts and explores while scored" |

A thin connector from panel (c)'s "blind families" label up to the dashed tiles in the top band, labelled "same protocol;
pending".

Optional inset **(draw only if the lead keeps it; not referenced from Section 6 text)**: under panel (b), a 60 mm strip "repeated
matches: lifetimes from random initialisation chained across matches; skill library persists (blue arrow between consecutive
lifetimes) or is reset (arrow struck through)", tag M.

### Caption

> **Fig. 4.** Experimental protocol. Top: task families by role; held-out families are never sampled in meta-training, and blind
> families are sealed before evaluation. (a) Meta-training: $N{=}128$ agents learn online on separate task instances and their
> slow parameters, optimiser moments and head predictors are averaged every four steps; there is no outer objective.
> (b) Deployment on a held-out family with frozen slow parameters, showing the three adaptation pathways: recurrent state,
> a restricted parameter subset updated every $K_u$ steps, and an optional non-parametric memory. Evaluation spans the whole
> lifetime, during which the agent continues to explore. (c) Evaluation design: units of replication, seed sets, the
> pre-registration sequence, and the corresponding treatment of the baselines, which are scored with deterministic actions.

### Checks before delivery

1. Eleven meta-training tiles (ten plus the weighted one), ten held-out, eight blind.
2. The averaging bar lists three things: slow parameters, both Adam moments, head predictors.
3. Panel (b) has no "adapt then test" split.
4. The asymmetry "agent explores; baselines deterministic" is visible in panel (c) and in the caption.
5. Items to confirm before final artwork: the number of validation families; the number of lifetimes per family and seed set
   printed in panel (c) (take from Section 7); that the blind set is still 8 families.

---

## Open items the figure-maker must not resolve alone

| Item | Where it appears | Placeholder to draw |
|---|---|---|
| Head-switching details beyond the takeover threshold (merge and low-reward routes) | Fig. 1, element 8 | the single dotted box "head selection $c_t$"; no internal detail |
| Arbiter constants (initial pairs, probe interval, maximum) | Fig. 4b | "blocks of 256 steps" only |
| Match agent: whether consolidation and self-imitation are active; $E$ | Fig. 2c footnote | "(to be confirmed)" |
| Skill-library variants' constants | Fig. 3b side boxes | names only, no numbers |
| Retrieval memory: $k$ and distance weighting per table | Fig. 3c | "nearest entries vote", no $k$ |
| Parameter counts for match, XLand and the two larger encoders | not drawn (Table 3 only) | — |
| Number of flagged input dimensions per meta-training run | Figs. 2a, 4b | "≤ 960" |
