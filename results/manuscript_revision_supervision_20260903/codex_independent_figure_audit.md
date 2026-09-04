# Independent Figure and Annotation Audit

Date: 2026-09-03

Scope: the four figures in the source-true current manuscript PDF compiled on
2026-09-03. This is a read-only audit.

## Verdict

All four figures need revision. Figures 2 and 3 contain spike matrices that
violate the paper's F2F at-most-once assumption. Figure 4 labels a pointwise hull
of three displayed traces as a symbolic reachable set. Figure 1 mixes hidden and
output semantics and has numerical provenance drift. These are scientific
meaning errors, not cosmetic polish.

## Figure 1 — revise and regenerate

- Inclusion: `sections/problem.tex:1-8`; source:
  `figs/ann_vs_snn.tex`; rendered on source-true PDF page 4.
- `sections/problem.tex:58-64` attributes times 5, 14, and 25 to hidden neurons,
  while `figs/ann_vs_snn.tex:253-259` labels the same values as output classes
  `c_7`, `c_0`, and `c_9`; the panel is titled “Output Spikes.”
- The bottom-right arrow originates from the output layer, but parts of the prose
  describe the panel as hidden activity. Choose one meaning and use it in the
  source, caption, and both revisiting-example paragraphs.
- `figs/fig1_expansion_meta_20260511.txt:26-38` does not match the current prose
  timings. Treat the numbers as an illustrative schematic or regenerate them
  from a frozen checkpoint and include a data/config manifest.
- Replace `FTF` with `F2F`; use `p_j` for input coordinates, `h_j` for hidden
  neurons, and `c_j` for output classes. Clarify the no-spike state and the fixed
  tie rule.
- Remove forced simultaneous width/height scaling of embedded raster panels;
  prefer vector primitives and width-only scaling. Set all final-size labels to
  at least 7 pt.
- Caption should say which panels are conceptual and which values are from the
  running example.

## Figure 2 — rebuild the example matrix

- Inclusion: `sections/representation.tex:45-52`; source:
  `figs/spike_pattern.tex`; rendered on page 9.
- The displayed traces at `figs/spike_pattern.tex:35-36,92-93,133-178` show the
  same neuron firing in multiple rows, contradicting F2F at-most-once semantics
  in `sections/problem.tex:90-95`.
- Use one legal synchronized example across the spike vectors, matrix, and layer
  collection, for example rows `[1,0,0,0]`, `[0,1,0,0]`, all-zero,
  `[0,0,1,0]`, all-zero. Verify every column sum is at most one.
- Add a visible has-fired mask or state in the construction; otherwise the figure
  teaches ordinary multi-spike raster semantics.
- Keep the caption's axis orientation, but state that the spike-pattern set is a
  semantic object and Algorithm 1 does not enumerate all hidden patterns.
- Increase gray contrast and final-size type to at least 7 pt.

## Figure 3 — rebuild using the same legal trace

- Inclusion: `sections/representation.tex:67-74`; source:
  `figs/effective_synapses.tex`; rendered on page 9.
- Spike rows at `figs/effective_synapses.tex:68-71,127-130,191-195` reuse active
  neurons across timesteps and therefore inherit Figure 2's F2F violation.
- Synchronize the masks with the corrected Figure 2 example and add a regression
  check that every neuron column is selected at most once.
- Replace the broadcast Hadamard annotation with the dimensionally explicit
  `W_i^eff[t] = W_i diag(s_{i-1}[t])`; show that the layer current is
  `W_i s_{i-1}[t] + b_i`, not the full membrane update.
- Use hatching or explicit 0/1 gates in addition to amber/gray so the meaning does
  not depend on color.

## Figure 4 — redesign the verification story

- Inclusion: `sections/verification.tex:323-342`; composite source:
  `figs/verification_fig.tex`; rendered on page 16.
- The purple region at `figs/verification_fig.tex:170-183` is generated from the
  pointwise minimum and maximum of three explicit traces in the last tracked
  generator. It is not evidence of the LP-relaxed symbolic reachable set.
- Either generate the actual verifier enclosure from a frozen run, or relabel it
  exactly as “pointwise hull of the three displayed executions.” Do not call the
  present graphic a symbolic reachable set.
- Replace continuous-looking latency shading with the discrete feasible latency
  set; use `x_{p_1}`, not `x_1`, and distinguish input `p_j`, hidden `h_j`, and
  class `c_j` labels.
- The three selected classes cannot by themselves establish certification. Show
  the minimum target-versus-competitor margin over all competitors, or qualify
  the panel as an illustration of selected classes.
- Replace the generic network icon with the actual logic:
  quantizer interval -> latency children -> relaxed margin test ->
  certificate/witness/unknown.
- Use distinct markers for overlapping cases, one shared legend, and at least
  7 pt final-size labels.

## Uniform visual rules

- Use `F2F` consistently.
- Use `p_j`, `h_j`, and `c_j` for input, hidden, and class roles.
- Encode exact binary events and relaxed variables with different symbols and
  redundant line/marker patterns.
- State `t=infinity` explicitly for no spike.
- Export vector PDF and inspect at final LNCS column scale and in grayscale.
