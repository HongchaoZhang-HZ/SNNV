# SNNV Figure Generation Prompts

Prompts for generating publication-quality figures via Gemini (or similar image generation model).
Organized by figure type, with FTF and rate-coding variants for each.

---

## Figure Type 1: Pipeline Diagrams

### Prompt 1A — FTF Pipeline

```
Create a clean, publication-quality horizontal pipeline diagram for "First-to-Fire (FTF) Star-Set Verification Pipeline" with a white background, using a professional scientific color palette (blues, teals, grays).

The pipeline flows left to right through these labeled stages, connected by arrows:

1. INPUT STAR (blue box):
   - Label: "Input Star I"
   - Show a small 2D polytope (diamond/hexagon shape) inside
   - Annotation below: "k perturbed pixels, x₀ ± ε"

2. BOX CORNER ENUMERATION (teal box):
   - Label: "2^k Corner Vertices"
   - Show a small cube with red dots at all 8 corners
   - Annotation below: "e.g. 2^10 = 1,024 corners"

3. FTF LATENCY ENCODING (orange box):
   - Label: "Latency Encode"
   - Show formula: t_k = ⌈(1 - x_k)(T-1)⌉ + 1
   - Small icon: a raster plot showing bright pixel → early spike, dark pixel → late spike
   - Annotation below: "Each neuron fires at most once"

4. SPIKE PATTERN GROUPING (green box):
   - Label: "Group by σ"
   - Show multiple corner dots being grouped into clusters (e.g., 3 clusters with different colored outlines)
   - Annotation below: "Corners sharing same spike timing → single propagation"

5. LAYER-BY-LAYER STAR PROPAGATION (purple box, wider than others):
   - Label: "Star Propagation through Layers"
   - Show a chain inside: Conv → LIF → Pool → Conv → LIF → Pool → FC
   - Small polytope shapes getting transformed at each step
   - Key formula: W_eff[t] = W ⊙ P[t]^T
   - Annotation below: "Effective synapse masks silent neurons"

6. OUTPUT BOUNDS (red/green box):
   - Label: "Output Bounds [lb_c, ub_c]"
   - Show a bar chart with 10 classes (0-9), class 7 highlighted as the winner
   - Annotation below: "argmin_c spike_time → class 7 verified robust"

Below the entire pipeline, add a dashed annotation line: "33-71× speedup over naive vertex simulation (k=10, T=25)"

Style: no gradients, flat colors, thin black outlines, Computer Modern or Helvetica font, suitable for a 2-column ACM paper figure (width ~7 inches, height ~2 inches).
```

### Prompt 1B — Rate-Coding Pipeline

```
Create a clean, publication-quality horizontal pipeline diagram for "Rate-Coding Star-Set Verification Pipeline" with a white background, using a professional scientific color palette (oranges, greens, grays) to visually distinguish it from the FTF pipeline.

The pipeline flows left to right through these labeled stages, connected by arrows:

1. INPUT STAR (blue box):
   - Label: "Input Star I"
   - Show a small 2D polytope inside
   - Annotation below: "k=5 perturbed pixels, x₀ ± ε"

2. AFFINE MAP (teal box):
   - Label: "FC₁: W₁x + b₁"
   - Show the polytope being linearly transformed (stretched/rotated)
   - Annotation below: "Exact affine image (Lemma 1), 784→64"

3. PREDICATE VERTEX ENUMERATION (orange box):
   - Label: "2^k Predicate Vertices"
   - Show a small hypercube with dots at corners
   - Annotation below: "Enumerate α-space corners"

4. CONCRETE LIF SIMULATION WITH RESET (red box, important):
   - Label: "LIF Simulation (with reset)"
   - Show a membrane voltage sawtooth trace: voltage rises, crosses threshold θ, drops by θ, rises again
   - Key equations inside: mem[t] = β·mem[t-1] + I, spk = 𝟙{mem ≥ θ}, mem -= spk·θ
   - Annotation below: "β=0.9, θ=1.0, T=10 timesteps"

5. SPIKE PATTERN GROUPING (green box):
   - Label: "Group by Pattern Key"
   - Show a hash table icon: multiple vertices mapping to pattern keys like "01001..."
   - Show "74 unique patterns" in a callout
   - Annotation below: "Temporal correlation compression: 74 vs 2^640 theoretical"

6. EFFECTIVE SYNAPSE + RATE NORMALIZATION (purple box):
   - Label: "Cumulative Effective Synapse"
   - Formula: E_g = Σ_t(W₂·S_g[t] + b₂), c_g = E_g / T
   - Show small arrows converging to a single output vector per group
   - Annotation: "b₂ added unconditionally at every t (rate-coding semantics)"

7. OUTPUT BOUNDS (red/green result box):
   - Label: "[lb_c, ub_c] per class"
   - Show bar chart: class 7 bar at ~6.48 (green), all others at ~0.39 or below (gray)
   - Big annotation: "Gap = 6.04"
   - Below: "100% coverage (82 test points: 32 vertices + 50 random)"

Style: flat colors, thin outlines, Helvetica font, suitable for 2-column ACM paper (width ~7 inches, height ~2.2 inches). No gradients, no 3D effects.
```

---

## Figure Type 2: Layer-by-Layer Propagation Visualization

### Prompt 2A — FTF Layer-by-Layer

```
Create a publication-quality multi-panel figure showing "Layer-by-Layer Reachable Set Propagation — First-to-Fire CNN" with 6 vertically stacked panels sharing the same horizontal axis (neuron index or spatial position). White background, professional blue/orange palette.

The figure shows how the reachable set transforms as it passes through a ConvSNN: Conv→LIF→Pool→Conv→LIF→Pool→FC.

Panel 1 — INPUT (top):
- Title: "Input Star (ε=0.05, k=10 pixels)"
- Show a 28×28 MNIST digit-7 grayscale image with 10 pixels highlighted in red/orange indicating the perturbed pixels
- Overlay: small colored intervals [x_k - ε, x_k + ε] shown as error bars on the highlighted pixels

Panel 2 — AFTER CONV1 + LIF1:
- Title: "After Conv1(1→12, 5×5) + LIF(β=0.95)"
- Show a heatmap of size 12 × 24 × 24 (12 channels, 24×24 spatial) — use one representative channel
- Color represents spike time: bright yellow = fires at t=1 (early), dark blue = fires at t=25 (late), black = never fires
- Show uncertainty as a band: for each spatial position, the range of possible spike times across all 1024 corners

Panel 3 — AFTER MAXPOOL1:
- Title: "After MaxPool(2×2)"
- Show the downsampled 12 × 12 × 12 feature map as a heatmap (one channel)
- Spike time ranges narrowed after pooling

Panel 4 — AFTER CONV2 + LIF2:
- Title: "After Conv2(12→64, 5×5) + LIF"
- Show 64-channel 8×8 feature map (pick 4 representative channels in a 2×2 grid)
- Spike timing ranges shown as color bands

Panel 5 — AFTER MAXPOOL2:
- Title: "After MaxPool(2×2)"
- Show 64 × 4 × 4 = 1024-dim flattened vector as a 1D bar chart
- Each bar shows the range [min_spike_time, max_spike_time] across corners

Panel 6 — FC OUTPUT (bottom):
- Title: "FC(1024→10) Output — Spike Times per Class"
- Show 10 bars (classes 0-9), each with a range [earliest, latest] spike time
- Class 7 highlighted in green: fires earliest across ALL 1024 corners
- Other classes shown in gray with later spike times
- Annotation: "Class 7 fires first → VERIFIED ROBUST"

Overall dimensions: suitable for a full-column figure (~3.3 inches wide, ~6 inches tall). Labels in Helvetica, 8pt font. Each panel separated by a thin gray line. Left y-axis labels for each panel. Shared bottom annotation: "T=25 timesteps, ε=0.05, 10 perturbed pixels, 1024 corner vertices evaluated"
```

### Prompt 2B — Rate-Coding Layer-by-Layer

```
Create a publication-quality 4-panel horizontal figure showing "Layer-by-Layer Reachable Set Propagation — Rate-Coding MLP" at ε=0.20, k=5 pixels. White background, orange/green/purple palette.

The 4 panels are arranged left-to-right, each showing the reachable set after one stage:

Panel 1 — FC1 CURRENT ENVELOPE:
- Title: "After FC₁ (784→64): Current Envelope"
- X-axis: neuron index (0-63)
- Y-axis: current value, range [-3.2, 4.8]
- For each of the 64 neurons, draw a vertical bar showing [min_current, max_current] across the input star
- Color: blue for the interval, orange dots for nominal (unperturbed) values
- Annotation: "Same current injected at all T=10 timesteps"

Panel 2 — LIF SPIKE RATE RANGE:
- Title: "After LIF (β=0.9, θ=1.0): Spike Rate per Neuron"
- X-axis: neuron index (0-63)
- Y-axis: spike rate (0 to 1.0)
- For each neuron, show the union of spike rates across all 74 discovered patterns
- This should look like: some neurons are always 0 (never fire), some have rate in [0.1, 0.3], some in [0.5, 0.8], etc.
- Show the discrete spike-rate values as horizontal tick marks (since rate = count/T, only values {0, 0.1, 0.2, ..., 1.0} are possible)
- Annotation: "74 unique spike patterns (vs 2^640 theoretical)"
- Small inset: show 3 example membrane traces — a sawtooth pattern with β=0.9 decay and θ=1.0 threshold reset

Panel 3 — FC2 CUMULATIVE EFFECTIVE SYNAPSE:
- Title: "After FC₂ (64→10): Effective Synapse"
- X-axis: output class (0-9)
- Y-axis: cumulative synapse value
- For each class, show the range of E_g[c] = Σ_t(W₂·S_g[t] + b₂) across all 74 pattern groups as a vertical bar
- Color bars by class: class 7 in green (highest), others in gray
- Annotation: "b₂ accumulated T=10 times (rate-coding)"

Panel 4 — CERTIFIED OUTPUT BOUNDS:
- Title: "Output Bounds: lb_c to ub_c (after ÷T)"
- X-axis: output class (0-9)
- Y-axis: output logit value
- For each class, draw a colored band from lb_c to ub_c
- Class 7: green band from ~6.48 (lower bound) — clearly separated above all others
- Other classes: gray bands, all below ~0.44
- Draw a red dashed line showing the gap: annotate "Gap = 6.04" with an arrow
- Scatter 82 test points (32 vertices as circles, 50 random as x-marks) overlaid — all within bounds
- Annotation: "FORMALLY VERIFIED ROBUST — 100% coverage"

Overall dimensions: ~7 inches wide × 2.5 inches tall (fits full width of 2-column paper). Panels share a consistent visual language. Helvetica font, 8pt labels. Thin gray panel separators.
```

---

## Figure Type 3: Conceptual / Overview Figures

### Prompt 3A — FTF Conceptual Figure

```
Create a publication-quality conceptual figure illustrating "First-to-Fire Verification: From Input Uncertainty to Certified Spike Timing." White background, minimalist style, blue/orange/green palette.

The figure has 3 rows, flowing top to bottom with arrows between them:

ROW 1 — INPUT UNCERTAINTY:
- Left: A 28×28 MNIST "7" digit image, with 10 pixels circled in orange
- Center: An enlarged view showing one pixel with a slider bar from x-ε to x+ε
- Right: A small 2D polytope (star set) labeled "Input Star I" — the k-dimensional box of uncertainty
- Arrow labeled: "Star.from_bounds(lb, ub)"

ROW 2 — SPIKE TIMING ENUMERATION (the key conceptual insight):
- Show a bifurcation diagram or decision tree:
  - One input pixel x_k on the left with value range [0.4, 0.6]
  - A curve showing the latency function t_k = ⌈(1-x_k)·24⌉ + 1
  - Two branches: x_k=0.4 → t_k=16, x_k=0.6 → t_k=11
  - For k=10 pixels, show this branching to 2^10=1024 possible spike timing combinations
- Below: Show 3 representative spike raster plots side by side (different colors):
  - Raster 1: "Corner v₁: spikes at t=[2,5,8,11,16,...]"
  - Raster 2: "Corner v₂: spikes at t=[1,4,7,10,15,...]"
  - Raster 3: "Corner v₃: same pattern as v₁" (grouped together!)
- Arrow with label: "Group corners sharing identical spike timing σ → fewer unique propagations"

ROW 3 — VERIFIED OUTPUT:
- Left: A schematic neural network (Conv→LIF→Pool→Conv→LIF→Pool→FC) shown as connected blocks
- Center: For each unique spike pattern group, show a small star polytope being propagated through the network (polytope shape transforming through layers)
- Right: A bar chart of 10 output classes showing spike timing, with class 7 colored green and labeled "FIRST TO FIRE" with a checkmark
- Banner below: "Verified: Class 7 fires earliest across ALL possible inputs in I"

Add a side annotation: "Key insight: Many corners share the same spike timing pattern → 33-71× fewer propagations needed"

Style: hand-drawn aesthetic with clean lines (like Nature/Science conceptual figures). Soft pastel fills, thin black outlines, 7 inches wide × 5 inches tall.
```

### Prompt 3B — Rate-Coding Conceptual Figure

```
Create a publication-quality conceptual figure illustrating "Rate-Coding Verification: Spike Pattern Enumeration and Temporal Correlation Compression." White background, orange/green/purple palette, minimalist scientific style.

The figure has 3 conceptual layers, arranged top to bottom:

LAYER 1 — THE CHALLENGE (top):
- Title above: "The Exponential State Space Challenge"
- Left side: Show a single LIF neuron icon receiving constant current I
- Center: Show the membrane voltage sawtooth trace over T=10 timesteps:
  - Membrane rises linearly with slope I
  - When it hits threshold θ=1.0, a spike occurs (vertical line) and membrane drops by θ
  - Then continues rising (with decay β=0.9)
  - Show 3-4 spikes over 10 timesteps
- Right side: Show a large binary matrix S ∈ {0,1}^{T × N} with some cells filled (spikes) and most empty
- Below: "Theoretical worst case: 2^(N·T) = 2^(64·10) = 2^640 possible spike patterns"
- This number should be visually emphasized (large, bold, red) to convey the scale

LAYER 2 — THE KEY INSIGHT (middle, visually emphasized):
- Title: "Temporal Correlation Compression"
- Show a conceptual diagram of the LIF dynamics creating correlations:
  - Draw one neuron's membrane trace with annotations:
    - "Spike at t=3 depletes membrane by θ"
    - "Recovery requires ~2 steps (β=0.9)"
    - "→ Cannot spike again at t=4" (red X)
    - "→ Next spike possible at t=5-6" (green check)
  - This creates a correlation structure: firing at t constrains firing at t+1, t+2, ...
- Below the trace, show the reduction visually:
  - Left: huge set labeled "2^640 patterns" (grayed out, with a large X through it)
  - Arrow labeled "LIF temporal constraints"
  - Right: tiny set labeled "74 patterns" (bright green, circled)
  - Ratio annotation: "10^190× reduction"

LAYER 3 — THE VERIFICATION RESULT (bottom):
- Left: Show the predicate space as a 2D square (α₁ vs α₂ axes)
  - Partition the square into ~5-6 colored regions, each labeled with a pattern ID (P₁, P₂, ...)
  - Show black dots at the 4 corners of the square (the enumerated vertices)
  - Each region has a constant output value c_g
- Center: Arrow labeled "E_g = Σ_t(W₂·S_g[t] + b₂), output = E_g/T"
- Right: The final output bound visualization:
  - 10 horizontal bars (classes 0-9)
  - Class 7 bar extends far to the right (value ~6.48), colored green
  - All other bars are short (values ~0-0.44), colored gray
  - A bracket showing "Gap = 6.04" between class 7 lower bound and nearest competitor upper bound
  - Label: "FORMALLY VERIFIED ROBUST"

Bottom banner: "SNNV exploits temporal correlation compression to make exact verification tractable"

Style: Clean, conceptual, suitable for Figure 1 of a conference paper. No code, no heavy math — visual storytelling. 7 inches wide × 5.5 inches tall. Helvetica font.
```

### Prompt 3C — Unified Conceptual Overview (Both Encodings)

```
Create a publication-quality conceptual overview figure titled "SNNV: Set-Based Reachability for Spiking Neural Networks" showing both the FTF and rate-coding verification pipelines in a single unified diagram. White background, professional color scheme.

The figure is organized as a Y-shaped diagram:

COMMON TRUNK (top center):
- A trained snntorch SNN model (shown as a neural network icon)
- Arrow down to: "SNNContainer" box that extracts:
  - Layer registry: Linear(W,b), Conv2d(W,b,s,p), MaxPool(k,s), LIF(β,θ)
  - Encoding scheme flag: FTF or Rate-Coding
- Arrow down to: "Input Star I = {c + Vα : Cα ≤ d}" shown as a polytope with labeled center c and generators V

BRANCH POINT (center):
- The path splits into two branches based on encoding_scheme:
- Left branch colored in BLUE tones (FTF)
- Right branch colored in ORANGE tones (Rate-Coding)

LEFT BRANCH — FIRST-TO-FIRE:
- Box 1: "Latency Encode" — icon showing bright→early, dark→late mapping
  - "Input at t=0 only"
- Box 2: "2^k Corner Vertices" — cube with dots
- Box 3: "Group by Spike Timing σ" — clustering icon
- Box 4: "Star Propagation via W_eff[t]" — polytope through layers
  - "Each neuron fires ≤ 1 time"
- Output: "argmin_c spike_time"
- Result callout: "33-71× speedup, k=10, T=25"

RIGHT BRANCH — RATE-CODING:
- Box 1: "Constant Current Injection" — icon showing same signal at every t
  - "Input replicated at all T timesteps"
- Box 2: "2^k Predicate Vertices" — hypercube corners
- Box 3: "Concrete LIF with Reset" — sawtooth membrane trace
  - "Neurons fire multiple times, mem -= θ"
- Box 4: "Group by Spike Pattern Key" — hash table icon
  - Callout: "Temporal Correlation Compression: 74 vs 2^640"
- Box 5: "E_g = Σ_t(W₂·S_g[t] + b₂), ÷T" — accumulation formula
- Output: "max spike rate per class"
- Result callout: "Gap = 6.04, 100% coverage"

CONVERGENCE (bottom center):
- Both branches converge to a shared output:
- "Certified Output Bounds [lb_c, ub_c]"
- "Robust if lb_{y*} > max_{c≠y*} ub_c"
- A green checkmark icon: "VERIFIED ROBUST"

SIDE TABLE (right margin, small):
| Property | FTF | Rate |
|----------|-----|------|
| Input | t=0 only | All t |
| Multi-spike | No | Yes (with reset) |
| Bias | On spike only | Every t |
| Output | argmin spike time | mean spike rate |
| Patterns | O((T+1)^N) | O(2^{N·T}) worst |

Style: Clean vector graphics, flat colors, no gradients, thin black outlines. Helvetica font. The two branches should be clearly distinguished by color (blue vs orange) but share the same visual language. Full-width figure for 2-column paper: 7 inches wide × 4.5 inches tall.
```

---

## Quick Reference

| ID | Type | Encoding | Description |
|----|------|----------|-------------|
| 1A | Pipeline | FTF | Horizontal flow: input star → corners → latency encode → group → propagate → output |
| 1B | Pipeline | Rate | Horizontal flow: input star → affine → vertices → LIF sim → group → effective synapse → output |
| 2A | Layer-by-layer | FTF | 6-panel vertical: input → Conv1+LIF → Pool → Conv2+LIF → Pool → FC output |
| 2B | Layer-by-layer | Rate | 4-panel horizontal: FC1 current → LIF spike rate → FC2 synapse → certified bounds |
| 3A | Conceptual | FTF | 3-row: input uncertainty → spike timing enumeration → verified output |
| 3B | Conceptual | Rate | 3-layer: exponential challenge → temporal correlation compression → verification result |
| 3C | Conceptual | Both | Y-shaped unified diagram: common trunk → FTF branch / rate branch → certified bounds |
