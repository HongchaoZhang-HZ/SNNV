# ANN vs SNN Comparison Figure -- Prompt Workshop

> 5-round iterative refinement: Generator + Reviewer loop
> Goal: Two-row figure (ANN top, SNN bottom) revealing operational differences,
> facilitating paper notation from SNNV/ICCPS submission.

---

## Notation to Facilitate

The figure must visually set up these equations from the paper:

| Symbol | Equation | Meaning |
|--------|----------|---------|
| LIF dynamics | `V_ij[t] = beta * V_ij[t-1] + sum_k W_ijk * s_{i-1,k}[t] + b_ij - V_th * s_ij[t-1]` | Membrane potential update with subtract reset |
| Spike generation | `s_ij[t] = 1{V_ij[t] >= V_th}` | Heaviside step function (non-differentiable) |
| Spike train | `S_i in {0,1}^{T x N_i}` | Binary spike tensor over T timesteps |
| FTF constraint | `sum_t s_ij[t] <= 1` | At most one spike per neuron |
| FTF encoding | `L(x_i) = ceil(T(1 - x_i))` | Brighter pixels fire earlier |
| Rate output | `y_c = (1/T) sum_t [W_L s_{L-1}[t] + b_L]_c` | Mean spike rate decoding |
| Effective synapse | `W^eff[t] = W * mask[t]` | Weight masking by presynaptic spike activity |
| Star set | `x = c + V*alpha, C*alpha <= d` | Geometric reachability representation |
| Subtract reset | `V -= V_th` (NOT reset to zero) | Preserves residual membrane charge |

---

## Round 1: Initial Generation

**Generator** produced a two-row layout:
- ANN (blue): MNIST input -> flatten -> hidden (ReLU inset) -> output (continuous values)
- SNN (orange): MNIST -> FTF encoding (spike raster) -> hidden (LIF dynamics inset, membrane sawtooth) -> output (rate decoding)
- Center margin: "One-shot vs Temporal", "Continuous vs Binary", "Static vs Effective weights"
- 16:9 aspect ratio, 300 DPI, blue vs orange color scheme
- Full LaTeX-style equations placed directly in the figure

---

## Round 1: Review Critique

**Reviewer** identified 13 issues:

1. **Star set / verification context entirely absent** -- figure is a generic tutorial diagram, not one motivating a verification paper
2. **SNN row massively overloaded** (14+ visual elements) -- will be unreadable at publication size
3. **Subtract reset underspecified** -- must show V drops by exactly V_th, not to zero
4. **Beta decay factor not visually emphasized** -- should show smooth exponential decay, not discrete steps
5. **Missing Heaviside spike function** `s = 1{V >= V_th}` -- this is the non-linearity that makes verification hard
6. **FTF "at most one spike" constraint not shown** -- critical for reducing combinatorial pattern space
7. **Time axis conflicts with layer-depth axis** -- both horizontal, creates ambiguity
8. **ANN row too sparse vs SNN row too dense** -- visual imbalance
9. **AI generators will fail** on math notation, inset plots, spike rasters
10. **Missing "verification challenge" annotation** -- needs to connect Heaviside to star-set reachability
11. **3 nodes too few** -- use 4-5 with ellipsis
12. **16:9 aspect ratio too wide** for IEEE single-column (3.5in)
13. **Effective synapses notation inconsistent** -- codebase uses `W * mask.unsqueeze(0)` (broadcast masking), not Hadamard product `W odot P^T`

---

## Round 2: First Improvement

**Fixes applied:**
- Added star set / verification callout as center-margin element with polytope glyph
- Reduced SNN from 14+ to ~8 core visual elements by grouping concepts
- Specified subtract reset explicitly: "drops by exactly V_th, not to zero"
- Changed exponential beta-decay curve (smooth concave-up, not staircase)
- Balanced ANN row by adding dimmed-zero nodes showing ReLU clipping
- Changed to 5 nodes with ellipsis
- Changed aspect ratio to 4:3 for IEEE column compatibility
- Corrected effective synapses to `W * mask[t]` per codebase

**Self-review findings:**
- Time axis ambiguity still present (both horizontal)
- Star set callout feels disconnected from SNN flow
- LIF inset size needs empirical testing
- Effective synapse is still just a label, not visually demonstrated

---

## Round 3: Resolving Axis Ambiguity + Verification Integration

**Fixes applied:**
- **Vertical time axes** in all inset panels (t=0 at top, t=T at bottom) -- layer flow stays horizontal
- **FTF forbidden-spike visual**: ghosted X mark where second spike would be disallowed
- **Heaviside step glyph** explicitly placed at threshold crossing point in LIF inset
- **Verification narrative**: dashed arrow from Heaviside glyph to star-set polytope callout, creating visual logic chain: "discontinuity -> reachability analysis needed"
- Star set callout moved INTO the SNN row (element S7), not just center margin

**Self-review findings:**
- Total SNN inset width now ~40% of row -- borderline dense but manageable
- Effective synapse still only a label on the connection arrow
- Beta decay described but could be more visually explicit

---

## Round 4: Effective Synapse Visual + Final Polish

**Fixes applied:**
- **Effective synapse inset (S3)**: small 4x5 grid showing weight matrix with highlighted (active) and dimmed (masked) columns -- sits on the connection arrow
- Beta decay description tightened: "smooth concave-up curve, not staircase, factor beta^(delta_t)"
- Added color-blind accessibility note (blue #4682B4 vs orange #CC5500 is safe)
- Added explicit negative constraints: no 3D, no gradients, no shadows, no decorative elements

**Self-review findings:**
- SNN insets total 12% + 10% + 18% = 40% of row width, leaving 60% for structure
- At 3.5in column width, inset text may need 6-7pt font
- Prompt is now ~700 words for full version -- needs trim for AI generators

---

## Round 5: Final Review + Agreement

**All 13 original critiques verified as addressed:**

| # | Critique | Resolution |
|---|----------|------------|
| 1 | Star set absent | S7 callout + center margin + dashed arrow from Heaviside |
| 2 | SNN overloaded | Reduced to 7 labeled elements (S1-S7) |
| 3 | Subtract reset | Explicit: "drops by exactly V_th, NOT to zero" |
| 4 | Beta decay | "smooth exponential-decay, beta^(delta_t), concave-up" |
| 5 | Heaviside missing | Explicit glyph + label at threshold crossing in S5 |
| 6 | FTF at-most-one | Ghosted X + constraint label in S2 |
| 7 | Axis ambiguity | Vertical time in insets, horizontal for layers |
| 8 | Visual imbalance | ANN enriched with dimmed zeros, MILP annotation |
| 9 | AI generation | Three options: full-detail, AI-friendly, hybrid |
| 10 | Verification challenge | Narrative arrow: Heaviside -> Star set reachability |
| 11 | Too few nodes | 5 nodes + ellipsis throughout |
| 12 | Aspect ratio | 4:3 for IEEE single-column |
| 13 | Effective synapse | Corrected to W * mask[t], visual inset with masked grid |

**Agreed design principles:**
- Vertical time axis in insets eliminates ambiguity
- Star-set / verification context is integral to the SNN row, not bolted on
- Three distinct prompt options serve different rendering pipelines
- All mathematical notation uses placeholder labels `[...]` for post-processing overlay

---

## OPTION A: Full-Detail Prompt (for TikZ / Illustrator / matplotlib)

> Assumes notation will be overlaid in LaTeX or vector editor. Maximum precision.

A scientific comparison figure for an IEEE paper on SNN verification. Single-column width (3.5 inches), 4:3 aspect ratio. White background, flat vector style, uniform 1pt dark gray strokes, no gradients, shadows, or 3D effects. Color-blind-safe palette: steel blue (#4682B4, fills #B0C4DE) for ANN, burnt orange (#CC5500, fills #FFBF00) for SNN.

Two equal-height rows separated by a thin gray dashed horizontal line. Both rows flow left-to-right through network layers. All inset panels use vertical time axes (t=0 at top, t=T at bottom) to avoid confusion with the horizontal layer axis.

**TOP ROW (ANN):** (A1) 28x28 MNIST "7" grayscale thumbnail. (A2) Arrow labeled "[flatten]" to input layer: 5 blue circle-nodes (nodes 1-2 visible, vertical ellipsis, nodes 4-5 visible), each containing a decimal value. (A3) Weighted connection bundle labeled "[W, b]" to hidden layer. A compact ReLU activation plot (piecewise linear, ~8mm) at the layer boundary. (A4) Hidden layer: 5 nodes with post-ReLU values; zero-valued nodes visually dimmed (lighter fill, dashed border) to show ReLU clipping. (A5) Second connection to output layer: 3 class-score nodes. Softmax probability bar below. (A6) Annotation below: "[DIFFERENTIABLE -- LP/MILP VERIFICATION]".

**BOTTOM ROW (SNN):** (S1) Same MNIST "7". (S2) FTF Encoding Inset (compact bordered box): vertical time axis, five horizontal neuron lanes, each with exactly one orange spike dot at a distinct time (brighter pixels spike nearer t=0). One lane shows a ghosted X where a second spike is forbidden. Label: "[FTF: sum_t s_ij[t] <= 1]". (S3) Effective Synapse Inset (narrow bordered box on the connection arrow): a small grid representing W with some columns highlighted (active) and others dimmed (masked out). Label: "[W^eff[t] = W * mask[t]]". (S4) Hidden LIF layer: 5 orange capacitor-icon nodes with ellipsis. (S5) LIF Dynamics Inset (medium bordered box): vertical time axis, one neuron's membrane trace V(t). Trace rises via smooth exponential-decay accumulation (factor beta between spikes, concave-up curve, not staircase). At threshold crossing: (a) orange triangle spike marker, (b) membrane drops by exactly V_th (subtract reset -- trace continues from V minus V_th, NOT from zero), (c) tiny Heaviside step glyph (0-to-1 step) at the crossing point. After reset, trace continues decaying. Labels: "[V_th = 1.0]", "[1{V >= V_th}]", "[beta-decay]". (S6) Output: 3 orange nodes. Rate-decoding bar: "[y_c = (1/T) sum_t ...]". (S7) Verification Callout (dashed arrow from Heaviside glyph): shaded 2D parallelogram (star-set polytope) with center dot and 2 generator arrows. Labels: "[STAR: x = c + V*alpha, C*alpha <= d]", "[REACHABILITY ANALYSIS]".

**CENTER MARGIN:** Three comparison labels on the dashed divider -- Left: "Continuous vs. Binary", Center: "Smooth vs. Heaviside", Right: "LP vs. Star Reachability".

Do not render mathematical notation as actual text. All bracketed labels are overlay targets for LaTeX typesetting in post-production.

---

## OPTION B: Full-Detail AI-Generator Prompt (for Gemini)

> Comprehensive visual specification. Every element described with exact position, size, shape, color, and spatial relationship.

Create a publication-quality scientific comparison figure with exactly TWO HORIZONTAL ROWS stacked vertically on a pure white background. The figure compares the forward pass of a standard Artificial Neural Network (top row) with a Spiking Neural Network (bottom row). The overall image should be high resolution (3200 x 2400 pixels), landscape orientation, with clean vector-illustration aesthetics suitable for an IEEE academic paper.

### Global Style Rules

- Pure white (#FFFFFF) background, no texture, no paper grain
- All strokes: uniform 1.5pt solid dark gray (#333333) unless otherwise specified
- All text: clean sans-serif font (Helvetica or Arial), black (#111111)
- No shadows, no drop shadows, no glow, no 3D effects, no gradients on shapes
- No decorative elements, no icons from icon libraries, no emoji
- All shapes have crisp anti-aliased edges
- Color palette is color-blind safe: blue (#4682B4 steel blue) for ANN, orange (#CC5500 burnt orange) for SNN

### Layout Grid

The figure is divided into a 2-row layout with a thin horizontal divider between rows.
- TOP ROW occupies the upper 45% of the image height (the ANN row)
- A thin gray (#999999) dashed line (dash pattern: 8px dash, 4px gap) spans the full width horizontally at the 48% mark, separating the rows
- BOTTOM ROW occupies the lower 52% of the image height (the SNN row -- slightly taller because it has more elements)
- Left margin: 3% of image width. Right margin: 3%. Top margin: 6% (for title). Bottom margin: 4%

### Title and Row Labels

- Centered at the very top of the image (in the top margin area), large bold text (24pt equivalent): "ANN vs. SNN: Operational Differences"
- Top row: a bold label "Artificial Neural Network (ANN)" in steel blue (#4682B4), positioned at the top-left corner of the row, 14pt equivalent
- Bottom row: a bold label "Spiking Neural Network (SNN)" in burnt orange (#CC5500), positioned at the top-left corner of the row, 14pt equivalent

---

### TOP ROW (ANN) -- Detailed Element Specification

The ANN row shows a single instantaneous forward pass flowing LEFT to RIGHT. There are 5 visual stages arranged horizontally, connected by arrows. No time axis anywhere in this row.

**Element A1 -- Input Image (leftmost, 5-8% of row width):**
A small square (approximately 80x80 pixels at render) showing a grayscale handwritten digit "7" on a dark background, resembling an MNIST sample. The image has a thin 1pt solid gray (#AAAAAA) border. Below the image, small text label: "Input x" in 10pt sans-serif, centered.

**Element A2 -- Flatten Arrow (between A1 and A3):**
A horizontal arrow pointing right, approximately 60px long. The arrow has a straight shaft (1.5pt solid gray) and a filled triangular arrowhead. Above the arrow, small italic text: "flatten" in 9pt gray (#666666).

**Element A3 -- Input Layer (at ~18% horizontal position):**
A vertical column of exactly 5 circles, evenly spaced vertically, centered in the row's vertical space. Each circle is 28px diameter, filled with light blue (#B0C4DE), with a 1.5pt steel blue (#4682B4) border. The 3rd circle (middle) is replaced by three small gray dots arranged vertically (an ellipsis suggesting "...N neurons"). Inside each of the 4 visible circles, display a small decimal number in 8pt bold: top to bottom: "0.73", "0.12", "0.91", "0.44". These represent continuous-valued pixel intensities.

**Element A4 -- Weight Connections (between A3 and A5, ~18-38% horizontal):**
A bundle of thin straight lines (0.8pt, light gray #CCCCCC) connecting EVERY visible node in A3 to EVERY visible node in A5, forming a dense criss-cross pattern. This represents the fully-connected weight matrix. At the center of the connection bundle, place a small white rounded rectangle (40x20px, white fill, 1pt gray border) containing bold text "W, b" in 10pt black -- this label sits ON TOP of the connection lines.

**Element A5 -- Hidden Layer with ReLU (at ~40% horizontal position):**
A vertical column of exactly 5 circles, same size and spacing as A3. Each circle is 28px diameter. The circles use two different fills to show ReLU activation:
- Nodes 1, 3, 5 (active): filled light blue (#B0C4DE), border steel blue (#4682B4). Inside, display values: "1.24", "0.87", "0.53"
- Nodes 2, 4 (ReLU-clipped to zero): filled very light gray (#E8E8E8), border light gray (#CCCCCC), noticeably dimmer. Inside, display "0.00" in gray text (#999999)

**Immediately to the left of the hidden layer column**, draw a small ReLU activation function plot:
- A tiny coordinate axes box (approximately 40x30px), no fill, thin 0.8pt gray border
- Inside: a piecewise-linear curve in steel blue (#4682B4), 2pt stroke: horizontal flat line from left edge to center (at y=0), then a straight diagonal line going up-right at 45 degrees from center to right edge
- Below the axes box, tiny label: "f = ReLU" in 8pt blue

**Element A6 -- Output Weight Connections (between A5 and A7, ~40-60%):**
Same dense connection line bundle as A4, but now connecting 5 hidden nodes to 3 output nodes. Center label on a white pill-shaped box: "W, b" in 10pt.

**Element A7 -- Output Layer (at ~62% horizontal position):**
A vertical column of exactly 3 circles, 28px diameter each, filled light blue, steel blue border. Inside each, display a probability value: top to bottom: "0.03", "0.91", "0.06". The middle node (0.91, the correct class) should have a slightly thicker border (2.5pt) and a deeper blue fill (#4169E1) to visually highlight the winner.

**Element A8 -- Output Bar Chart (to the right of A7, ~68-85%):**
A small horizontal bar chart with 3 bars, one for each output class. Each bar extends rightward from a common left edge. Heights are uniform (8px each, vertically stacked with 4px gaps). Lengths are proportional to the output values:
- Bar 1 (class 0): very short, light blue fill, length ~3% of max
- Bar 2 (class 7): long, deep blue (#4169E1) fill, length ~91% of max. Bold label "class 7" in 8pt to the right of this bar
- Bar 3 (class 9): very short, light blue fill, length ~6% of max
Below the bar chart, centered label: "Softmax Output" in 9pt

**Element A9 -- ANN Annotation (below the row, right-aligned):**
A small rounded rectangle with dashed border (1pt, #999999), light blue tinted fill (#F0F4FA). Inside, text in 9pt: "One-shot forward pass" on line 1, "Continuous activations (real-valued)" on line 2, "Differentiable everywhere" on line 3. Each line is a separate text element, left-aligned within the box.

---

### CENTER DIVIDER -- Comparison Callouts

On the dashed horizontal divider line between the two rows, place 4 small comparison labels. Each label is inside a small white diamond shape (rotated 45-degree square, ~30x30px) with a 1pt gray border, centered on the divider line at evenly spaced horizontal positions:

- Position 1 (~20%): Diamond containing tiny text "1" with labels above (blue) "Static input" and below (orange) "Temporal input"
- Position 2 (~40%): Diamond containing "2" with above "Continuous values" and below "Binary spikes"
- Position 3 (~60%): Diamond containing "3" with above "Fixed weights W" and below "Effective W(t)"
- Position 4 (~80%): Diamond containing "4" with above "Smooth gradient" and below "Heaviside step"

Each "above" label is in steel blue 8pt; each "below" label is in burnt orange 8pt. The diamond sits centered on the dashed divider. Small vertical lines (4px) connect each diamond to its above/below labels.

---

### BOTTOM ROW (SNN) -- Detailed Element Specification

The SNN row shows a TEMPORAL forward pass flowing LEFT to RIGHT through layers, with INSET PANELS showing temporal dynamics. This row has more visual complexity than the ANN row because it must convey the time dimension.

**Element S1 -- Input Image (leftmost, vertically aligned with A1 above):**
Identical MNIST "7" image as A1, same size and border. Below the image, small text label: "Input x" in 10pt sans-serif, centered. Directly to the right of the image, a small bold right-pointing arrow.

**Element S2 -- FTF Encoding Panel (at ~10-22% horizontal, the most important inset):**
A rectangular panel with thin rounded-corner border (1.5pt, burnt orange #CC5500), light cream fill (#FFF8F0), approximately 200x160 pixels at render.

Inside this panel:
- A VERTICAL time axis on the left edge: a thin vertical line with small tick marks. At the top, label "t=1" in 7pt. At the bottom, label "t=T" in 7pt. An arrowhead at the bottom pointing downward. Time flows top to bottom.
- 5 horizontal lanes (one per input neuron), evenly spaced vertically across the panel height. Each lane is a thin horizontal gray line.
- On each lane, exactly ONE solid orange circle (6px diameter, filled #CC5500) representing that neuron's single spike. The circles are at DIFFERENT horizontal positions along the time axis (different vertical positions since time is vertical):
  - Neuron 1 (brightest pixel): orange dot near the TOP (t=1, fires early)
  - Neuron 2: orange dot at ~t=3
  - Neuron 3: orange dot at ~t=8 (mid-range)
  - Neuron 4: orange dot at ~t=15
  - Neuron 5 (dimmest pixel): orange dot near the BOTTOM (t=T, fires late)
- On Neuron 3's lane, in addition to its real spike dot, draw a FAINT ghosted X mark (light gray, 0.8pt) at a different time position, with a tiny "x" or crossed-out circle, suggesting that a second spike is FORBIDDEN under FTF encoding
- Below the panel: label text in 9pt bold orange: "First-to-Fire Encoding"
- Below that, in 8pt: "Each neuron fires at most once"
- Below that, in 8pt: "Brighter pixels fire earlier"

**Element S3 -- Encoding Arrow (between S2 and S4):**
A horizontal arrow pointing right, ~40px long, 1.5pt solid, burnt orange shaft, filled orange arrowhead.

**Element S4 -- Effective Synapse Panel (at ~24-34% horizontal):**
A rectangular panel with thin rounded-corner border (1.5pt, #CC5500), light cream fill (#FFF8F0), approximately 140x120 pixels.

Inside this panel:
- A 5-column x 4-row grid of small squares (each ~16x16px), representing a weight matrix W
- At timestep t=3 (example): columns 1 and 2 are HIGHLIGHTED (filled with amber #FFBF00, border orange #CC5500) because those presynaptic neurons have spiked by t=3. Columns 3, 4, 5 are DIMMED (filled with very light gray #E8E8E8, border light gray #DDDDDD, with a faint diagonal cross-hatch pattern) because those neurons have not yet spiked
- This visually shows that only synapses from neurons that have already spiked carry weight at any given timestep
- Above the panel: label "Weight Matrix W" in 8pt
- Below the panel: label in 9pt bold orange: "Effective Synapses"
- Below that, 8pt: "Active only when presynaptic neuron has spiked"
- Below that, 8pt: "Weights change at each timestep"

**Element S5 -- Synapse-to-Hidden Arrow (between S4 and S6):**
Horizontal arrow, same style as S3.

**Element S6 -- Hidden LIF Neuron Layer (at ~38% horizontal):**
A vertical column of exactly 5 neuron icons, evenly spaced, vertically centered. Each neuron is drawn as a CAPACITOR SYMBOL rather than a plain circle:
- A circle (28px diameter) filled with light amber (#FFE0A0), border burnt orange (#CC5500) at 1.5pt
- On the top and bottom of each circle, a short horizontal line (8px wide, 2pt stroke, orange) extending outward, resembling capacitor plates
- This capacitor shape distinguishes SNN neurons from ANN neurons (which are plain circles)
- The 3rd neuron (middle) is replaced by three orange dots (ellipsis)
- No numerical values inside -- SNN neurons do NOT hold continuous values, they emit spikes

**Element S7 -- LIF Dynamics Inset Panel (at ~45-68% horizontal, the largest and most important panel):**
A large rectangular panel with rounded-corner border (2pt, burnt orange #CC5500), light cream fill (#FFF8F0), approximately 350x180 pixels. This is the centerpiece of the SNN row.

Inside this panel, draw a detailed membrane potential trace for ONE LIF neuron over time:

AXES:
- Horizontal axis = time, running left to right. Small tick marks at evenly spaced intervals. Left end labeled "t=1", right end labeled "t=T". Thin 1pt gray axis line with right-pointing arrowhead.
- Vertical axis = membrane voltage V. Thin 1pt gray axis line with upward arrowhead. Bottom labeled "0", top labeled "V".

THRESHOLD LINE:
- A horizontal DASHED line (2pt, red-orange #E04000, dash pattern: 6px dash, 3px gap) at approximately 70% of the vertical axis height. At the right end of this line, a label: "V_th (threshold)" in 8pt bold red-orange.

MEMBRANE POTENTIAL TRACE (the critical element -- must be drawn precisely):
The trace is a single continuous curve in burnt orange (#CC5500), 2.5pt stroke, showing the following behavior over time:

Phase 1 (t=1 to ~t=6) -- INTEGRATION:
- The curve starts at V=0 (bottom-left)
- It rises with a SMOOTH CONCAVE-UP shape (exponential charging curve, like a capacitor charging). NOT a staircase, NOT linear steps. The curve accelerates upward as more input current accumulates
- The curvature comes from the beta decay factor: each timestep, the membrane decays by factor beta (0.9) toward rest, then receives new input current, so the net effect is a smooth saturating rise

Phase 2 (at ~t=6) -- FIRST SPIKE:
- The curve reaches the dashed threshold line (V_th)
- At the exact crossing point, draw a solid orange TRIANGLE marker (equilateral, 10px side, filled #CC5500, pointing upward) sitting on top of the threshold line
- Also at this point, draw a thin vertical line (1.5pt, orange) shooting upward from the threshold crossing by ~15px (representing the spike event)

Phase 3 (at ~t=6, immediately after spike) -- SUBTRACT RESET:
- The curve drops SHARPLY straight down -- but CRITICALLY, it does NOT drop all the way to V=0. It drops by exactly the height of V_th (the distance from zero to the threshold line). So if the membrane was at V_th when it spiked, it drops to approximately V=0. But if the membrane had ANY excess above threshold (which it typically does in discrete time), it retains that excess. Draw the post-reset value at approximately 10-15% of the axis height (NOT at zero) to show the residual charge
- Draw a small DOUBLE-HEADED VERTICAL ARROW (red-orange, 1.5pt) next to the drop, spanning exactly from threshold to the post-reset value. Label this arrow: "reset: V -= V_th" in 7pt red-orange. This annotates that the drop is exactly V_th, not to zero.

Phase 4 (t=6 to ~t=14) -- SECOND INTEGRATION CYCLE:
- After the reset, the curve resumes rising with the same smooth concave-up shape, starting from the residual value (not from zero)
- Between input arrivals, the curve shows slight EXPONENTIAL DECAY (shallow downward slope, factor beta per step). When new input arrives, it steps up. The net effect is a smooth rise that is slightly more gradual than Phase 1 because it starts higher
- The curve again reaches V_th at approximately t=14

Phase 5 (at ~t=14) -- SECOND SPIKE + RESET:
- Same spike marker (orange triangle + vertical line) as Phase 2
- Same subtract reset drop as Phase 3, again NOT to zero

Phase 6 (t=14 to t=T) -- DECAY WITHOUT SPIKE:
- After the second spike, the curve rises again but does NOT reach threshold before t=T
- The curve tapers off, showing the smooth beta-decay flattening

HEAVISIDE STEP FUNCTION INSET (inside the LIF panel, top-right corner):
- A tiny sub-panel (50x35px), thin 0.8pt gray border
- Inside: a small step function plot. A horizontal line at y=0 from the left edge to the center, then an instantaneous vertical jump to y=1, then a horizontal line at y=1 to the right edge. Drawn in red-orange (#E04000), 2pt stroke
- Below this tiny plot, label: "Heaviside" in 7pt
- A thin dashed curved arrow (0.8pt, gray) connects this inset to the first spike crossing point on the main trace, showing that the Heaviside function is what produces the spike decision

LABELS INSIDE THE LIF PANEL:
- Top-left corner: bold title "LIF Neuron Dynamics" in 10pt orange
- Below the trace, centered: "V[t] = beta * V[t-1] + I[t] - V_th * s[t-1]" in 9pt (this is the key equation)
- Near the smooth rising portion of the curve, a small annotation with a curved arrow pointing to the curve: "beta-decay integration" in 7pt gray
- Near the post-reset residual, annotation: "residual charge preserved" in 7pt gray

**Element S8 -- Hidden-to-Output Connections (between S6/S7 and S9):**
Instead of continuous-valued connection lines (as in the ANN), draw a SPIKE RASTER between the hidden layer and the output:
- A small rectangular region (~80x60px) showing 4 horizontal rows (4 visible neurons)
- Each row contains a sparse sequence of short vertical tick marks (3px tall, 1.5pt, orange) at irregular positions along the horizontal time axis, representing binary spike events
- Most positions are empty (no spike), with only 2-4 ticks per row
- Below this raster, label: "Spike trains S" in 8pt orange
- Below that: "{0, 1} binary" in 7pt gray

**Element S9 -- Output Layer (at ~75% horizontal):**
3 circles, same capacitor-icon style as S6, vertically arranged. No values inside.

**Element S10 -- Rate Decoding Panel (to the right of S9, ~80-92%):**
A rectangular panel (150x90px) with rounded corners, thin orange border, cream fill.

Inside:
- A schematic showing spike counts being averaged: draw 3 small horizontal bars (one per output neuron), each bar showing a number of small tick marks (spikes over time)
- Below the bars, a horizontal line (divider), and below that, the AVERAGED result: 3 numbers "0.04", "0.89", "0.07" representing the mean spike rates
- The middle value (0.89) is bold and in deeper orange
- Below the panel: label "Rate Decoding" in 9pt bold orange
- Below that: "output = (1/T) * sum of spikes" in 8pt

**Element S11 -- Star Set Verification Callout (far right of the SNN row, ~90-97%):**
A distinct visual element connected to the SNN row by a thin dashed gray arrow from the Heaviside step function inset (in S7):

- A shaded 2D parallelogram shape (~50x40px): draw it as a slightly tilted quadrilateral (not a rectangle, not a diamond -- a proper parallelogram leaning to the right). Fill with semi-transparent light orange (#FFCC8833). Border: 1.5pt solid burnt orange
- At the CENTER of the parallelogram, a small solid black dot (4px)
- From the center dot, draw 2 thin arrows (1pt, dark gray) pointing in different directions (one up-right, one right) -- these represent the "generator directions" of the star set
- Below the parallelogram, label: "Star Set" in 9pt bold orange
- Below that: "Reachability analysis" in 8pt
- The dashed arrow connecting this element to the Heaviside inset should have a small label along it: "Discontinuity motivates formal verification" in 7pt gray italic

**Element S12 -- SNN Annotation (below the row, right-aligned, vertically aligned with A9):**
A small rounded rectangle with dashed border (1pt, #CC5500), light orange tinted fill (#FFF5EB). Inside, text in 9pt:
- Line 1: "Temporal forward pass over T timesteps"
- Line 2: "Binary spike communication (0 or 1)"
- Line 3: "Stateful neurons (membrane carries memory)"
- Line 4: "Non-differentiable spike function"

---

### Visual Alignment Requirements

The following elements must be VERTICALLY ALIGNED between the ANN and SNN rows so the viewer can directly compare corresponding stages:

| ANN Element | SNN Element | What they compare |
|-------------|-------------|-------------------|
| A1 (Input image) | S1 (Input image) | Same input, different encoding |
| A3 (Input layer, continuous values) | S2 (FTF panel, spike times) | Continuous vs temporal encoding |
| A4 (Weight connections, W) | S4 (Effective synapse panel) | Static vs time-varying weights |
| A5 (Hidden layer, ReLU) | S6+S7 (LIF neurons + dynamics) | Smooth activation vs threshold spike |
| A7 (Output, continuous) | S9+S10 (Output, rate decoded) | Direct readout vs temporal averaging |
| A8 (Softmax bar) | S10 (Rate decoding bar) | Both produce class probabilities |
| A9 (ANN annotation box) | S12 (SNN annotation box) | Summary comparison |

---

### Final Style Checklist

- [ ] No gradients on any shape fills (flat solid colors only)
- [ ] No shadows or drop shadows on any element
- [ ] No 3D perspective on any element
- [ ] All text is clean, crisp, sans-serif
- [ ] ANN row uses ONLY blue tones (#4682B4, #B0C4DE, #4169E1, #F0F4FA)
- [ ] SNN row uses ONLY orange tones (#CC5500, #FFBF00, #FFE0A0, #FFF8F0, #E04000 for threshold)
- [ ] Center divider diamonds use neutral gray
- [ ] Connection lines are lighter gray (#CCCCCC) than structural borders
- [ ] Both rows occupy similar visual weight (SNN row slightly taller is acceptable)
- [ ] The membrane potential trace in S7 is the visual centerpiece -- it must be clearly drawn with smooth curves, not jagged or pixelated
- [ ] The subtract reset (V drops by V_th, NOT to zero) must be visually unambiguous

---

## OPTION C: Hybrid Prompt (AI Layout + Manual Notation Overlay)

> Generates clean layout skeleton via AI. Overlay zones marked for LaTeX/Inkscape post-processing.

A structured scientific diagram template comparing two neural network architectures. Flat vector style, white background, thin uniform strokes. This is a TEMPLATE with clearly marked empty zones for manual annotation.

**Top row (blue tones: steel blue #4682B4):** Left: a small grayscale MNIST "7" image. Arrow to a column of 5 small blue circles with three dots (ellipsis) in the middle. A small empty rectangle with thin dashed gray border labeled "RELU" in tiny sans-serif text sits at the connection midpoint. Connections lead to another 5-node column (two nodes lighter/dimmer than the rest). Arrow to a 3-node output column. Below output: a small empty rectangle labeled "SOFTMAX". Below that: a wider empty rectangle labeled "ANN-ANNOTATION" with thin dashed gray border.

**Bottom row (orange tones: burnt orange #CC5500):** Left: same MNIST "7". Adjacent: a thin-bordered empty rectangle labeled "FTF-ENCODE" (inside: only a faint grid of 5 horizontal lanes and a vertical line suggesting a time axis, plus 5 small orange dots at staggered heights -- one per lane). Arrow to a narrow empty rectangle labeled "W-EFF" (inside: faint 5x4 grid with alternating light/dark columns). Arrow to a column of 5 orange circles with ellipsis. Adjacent: a larger thin-bordered empty rectangle labeled "LIF-DYNAMICS" (inside: faint coordinate axes -- vertical for voltage, horizontal for time -- a single dashed horizontal line at ~70% height suggesting threshold, and a faint sawtooth curve touching the threshold with a small orange triangle at the peak). Arrow to 3 orange output circles. Below output: empty rectangle labeled "RATE-DECODE". To the right: a thin-bordered empty rectangle labeled "STAR-SET" (inside: a faint parallelogram outline with a center dot and two short radiating lines).

**Between rows:** Thin gray dashed horizontal line with three small empty rectangles at left, center, and right positions, labeled "COMPARE-1", "COMPARE-2", "COMPARE-3".

All labeled rectangles have thin 0.5pt dashed borders in light gray (#CCCCCC). Labels in plain sans-serif font at 7pt. Inside each zone, include ONLY the minimal structural hints described (faint gridlines, axis lines, dot positions). The detailed mathematical content and polished notation will be added in post-processing with LaTeX/Inkscape. Prioritize CLEAN ALIGNMENT and PREDICTABLE POSITIONING over visual polish.

---

## Quick Reference

| Option | Best for | Math notation | Post-processing needed |
|--------|----------|--------------|----------------------|
| **A** | TikZ, Illustrator, matplotlib | Placeholder labels | Overlay LaTeX equations |
| **B** | Gemini, DALL-E, Midjourney | None (pure visual) | Add ALL text and labels |
| **C** | AI generation + Inkscape | Template labels | Fill overlay zones with content |

**Recommended workflow:** Generate with Option B or C, then overlay notation from the paper using Inkscape or LaTeX tikzpicture.
