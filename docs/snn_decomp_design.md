# SNN Decomposition – Engineering Design

## 1. Introduction
- **Objective**: Formalise the software components required to decompose spiking neural networks (SNNs) into analysis-ready artifacts.
- **Scope**: Focuses on offline analysis of trained SNN checkpoints, from trace capture through solver integration and reporting.
- **Users**: Research engineers building verification/interpretability tooling and data scientists exploring SNN behaviour.

## 2. System Architecture
The system is organised around six cooperating subsystems:
1. Container for SNN layers
2. Spiking pattern extraction
3. Decomposition engine
4. Property specification
5. Backend solver interface
6. Result analysis and visualisation

Each subsystem maps to one or more modules/classes described below.

## 3. Component Specifications

### 3.1 Container for SNN Layers
**Responsibilities**
- Register and catalogue SNN layers (ordering, connectivity, metadata).
- Provide read-only views of parameters, shapes, activation statistics, and provenance.
- Support export into interoperability formats (e.g., ONNX) for downstream tools.

**Key Types**
- `SNNModelRegistry`
  - `register(layer_name: str, layer: nn.Module, *, attrs: dict) -> None`
  - `iter_layers() -> Iterable[SNNLayerRecord]`
  - `summary(include_parameters: bool = False) -> str`
  - `to_onnx(path: Path, sample_input: torch.Tensor) -> None`
  - `get_graph() -> nx.DiGraph` (optional visualisation helper)
- `SNNLayerRecord`
  - `name: str`
  - `layer_type: str`
  - `params: dict`
  - `metadata: dict`

**Notes**
- Must track provenance (checkpoint path, data pre-processing, version info).
- Anticipate support for standard SNNTorch layers (LIF, ConvLIF, pooling, dense).

### 3.2 Spiking Pattern Extraction
**Class Design Goal**
Translate raw SNN simulations into structured, reusable data objects that expose spike and voltage traces per layer.

**Core Classes**
- `SpikingPatternRecorder`
  - **Purpose**: orchestrate simulations and capture traces.
  - **Attributes**:
    - `model: nn.Module` – target SNN under analysis.
    - `device: torch.device` – execution context for simulations.
    - `layer_hooks: dict[str, HookHandle]` – registered forward hooks for trace capture.
    - `output_dir: Path | None` – optional default export location.
  - **Key Methods**:
    - `__enter__/__exit__` – manage hook lifecycle via context manager.
    - `configure_layers(layers: Sequence[str]) -> None` – limit recording scope.
    - `record(inputs: torch.Tensor, *, num_steps: int, reset: bool = True) -> SpikeTraceBundle` – run simulation and collect traces.
    - `export(bundle: SpikeTraceBundle, path: Path, fmt: Literal['csv', 'json', 'npz', 'hdf5']) -> Path` – persist captured data.
    - `plot(bundle: SpikeTraceBundle, layer_id: str, neuron_subset: Sequence[int] | None = None) -> Figure` – quick visual inspection.
    - `_reset_state() -> None` – internal helper leveraging `snntorch.utils.reset`.

- `SpikeTraceBundle`
  - **Purpose**: immutable container for recorded traces.
  - **Fields**:
    - `spikes: dict[str, torch.Tensor]` – binary matrices `[T, B, N]` keyed by layer id.
    - `voltages: dict[str, torch.Tensor | None]` – optional analog traces keyed by layer id.
    - `metadata: dict` – simulation config (num steps, stimuli ids, timestamp).
  - **Methods**:
    - `layer(layer_id: str) -> LayerTrace` – convenience accessor.
    - `to_dict() -> dict` – serialisation helper for JSON-like formats.
    - `save(path: Path, fmt: Literal['npz', 'pt']) -> None` – delegated persistence.

- `LayerTrace`
  - **Purpose**: represent the traces for a single layer.
  - **Fields**: `spikes: torch.Tensor`, `voltages: torch.Tensor | None`, `layer_metadata: dict`.
  - **Methods**: `spike_rate(dim: int = 0) -> torch.Tensor`, `window(t_start: int, t_end: int) -> 'LayerTrace'`.

**Collaborators & Interactions**
1. `SpikingPatternRecorder.configure_layers` registers hooks on target layers before simulation.
2. `record` executes the model for `num_steps`, collecting spikes/voltages into tensors.
3. Traces are packaged into a `SpikeTraceBundle` for downstream decomposition and property evaluation.
4. Optional `export` and `plot` methods expose data to external analysis workflows.

**Implementation Notes**
- Hooks should capture both discrete spikes and membrane voltages where the model exposes them.
- `SpikeTraceBundle` instances should be treated as immutable once created to avoid accidental mutation across pipelines.
- Support chunked/streaming recording for long simulations that exceed in-memory capacity.

### 3.3 Decomposition Engine
**Responsibilities**
- Join layer definitions with recorded activity to produce `DecompositionUnit`s.
- Serialise units for solver consumption and reload them for repeat analysis.
- Allow pluggable strategies for layer-specific decomposition logic.

**Key Types**
- `DecompositionEngine`
  - `register_strategy(layer_type: Type[nn.Module], strategy: LayerDecomposer) -> None`
  - `build_units(model_registry: SNNModelRegistry, traces: SpikeTraceBundle) -> list[DecompositionUnit]`
  - `save_units(units: Sequence[DecompositionUnit], directory: Path) -> None`
  - `load_units(directory: Path) -> list[DecompositionUnit]`
- `LayerDecomposer` (abstract)
  - `decompose(layer: SNNLayerRecord, trace: LayerTrace) -> DecompositionUnit`
- `DecompositionUnit`
  - `layer_id: str`
  - `parameters: dict`
  - `spike_trace: torch.Tensor`
  - `voltage_trace: torch.Tensor`
  - `input_bounds: torch.Tensor | None`
  - `metadata: dict`

**Notes**
- `LayerTrace` denotes the slice of `SpikeTraceBundle` aligned to a layer.
- Strategies needed for conv, dense, pooling (and later recurrent) layers.

### 3.4 Property Specification
**Responsibilities**
- Express the behaviours to check or explain (robustness, spike rate limits, temporal motifs).
- Attach properties to decomposition units or model-level artefacts.

**Key Types**
- `PropertyManager`
  - `create(kind: PropertyKind, **kwargs) -> Property`
  - `attach(property_id: str, unit_id: str) -> None`
  - `to_json(path: Path) -> None`
  - `from_json(path: Path) -> PropertyCatalog`
- `Property`
  - `id: str`
  - `kind: PropertyKind`
  - `payload: dict`
- `PropertyKind` (enum)
  - `ROBUSTNESS`, `SPIKE_RATE`, `TEMPORAL_PATTERN`, `CUSTOM`

**Notes**
- Properties may reference temporal windows or aggregate statistics (pending decision).
- Consider templating to reduce boilerplate for common property shapes.

### 3.5 Backend Solver Interface
**Responsibilities**
- Translate decomposition units + properties into the representation expected by solvers.
- Manage solver execution (timeouts, retries) and normalise results back into internal schema.

**Key Types**
- `SolverAdapter` (abstract)
  - `supports(property: Property) -> bool`
  - `prepare(unit: DecompositionUnit, property: Property) -> BackendPayload`
  - `solve(payload: BackendPayload, *, timeout: int) -> SolverResult`
- `SolverResult`
  - `status: Literal["sat", "unsat", "unknown", "timeout"]`
  - `witness: dict | None`
  - `diagnostics: dict`

**Implementation Targets**
- `MILPSolverAdapter`
- `SMTSolverAdapter`
- `CustomHeuristicAdapter`

### 3.6 Result Analysis & Visualisation
**Responsibilities**
- Interpret solver results into human-readable insights.
- Provide plotting/reporting utilities for trace overlays, neuron heatmaps, property outcomes.

**Key Types**
- `AnalysisReporter`
  - `summarise(results: Sequence[SolverResult]) -> str`
  - `render_heatmap(unit: DecompositionUnit, metric: str, path: Path) -> None`
  - `export_report(results, path: Path, fmt: Literal["html", "md"]) -> None`

**Notes**
- Should integrate with existing Matplotlib/Seaborn tooling.
- Consider hooking into notebooks for interactive exploration.

## 4. Workflows
1. **Trace Generation**
   - Instantiate `SNNModelRegistry` from checkpoint.
   - Use `SpikingPatternRecorder.record` on chosen stimuli; persist the resulting `SpikeTraceBundle`.
2. **Layer Decomposition**
   - Feed registry + trace bundle into `DecompositionEngine.build_units`.
   - Persist generated `DecompositionUnit`s for reuse.
3. **Property Definition & Assignment**
   - Create properties via `PropertyManager`; attach to relevant units.
4. **Solver Execution**
   - Select appropriate `SolverAdapter`; call `solve` per unit/property pair.
   - Collect `SolverResult`s, capture diagnostics.
5. **Analysis & Reporting**
   - Run `AnalysisReporter` to summarise outcomes, generate plots, and export reports.

## 5. Data & File Layout
- `artifacts/registry/*.json` – serialised model registries.
- `artifacts/traces/*.npz` – spike/voltage bundles.
- `artifacts/decomposition/*.json` – decomposition units and metadata.
- `artifacts/properties/*.json` – property definitions and assignments.
- `artifacts/results/*.json` – solver outputs with provenance.

## 6. Testing Strategy
- **Unit Tests**: isolate each component (mock torch modules, stub solver adapters).
- **Golden Trace Tests**: ensure deterministic decomposition for a fixed checkpoint/input pair.
- **Integration Tests**: exercise trace generation → decomposition → mock solver pipeline.
- **Property-Based Tests**: validate `LayerDecomposer` invariants (dimension checks, value ranges).

## 7. Open Questions
- Handling of recurrent/feedback connections during decomposition.
- Need for streaming trace capture to avoid memory pressure on long runs.
- Priority of solver targets (ONNX→MILP vs. PyTorch JIT→SMT vs. custom heuristics).
- Default representation for temporal properties (windowed vs. aggregate stats).

## 8. Near-Term Actions
1. Prototype `SNNModelRegistry` around existing ConvSNN checkpoint loading.
2. Implement `SpikingPatternRecorder` MVP leveraging snntorch utilities.
3. Draft `LayerDecomposer` strategies for dense and convolutional layers.
4. Demonstrate end-to-end pipeline with a stub solver adapter for smoke testing.

## 9. References
- `main.ipynb`, `decompose.ipynb` – existing spike tracing workflows.
- SNNTorch docs (`snntorch.utils.reset`, voltage tracing utilities).
- Solver documentation (Gurobi/CPLEX for MILP, Z3/dReal for SMT) for adapter design.
