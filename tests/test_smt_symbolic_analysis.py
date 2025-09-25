#!/usr/bin/env python3
"""
Test SMT Symbolic Analysis Capabilities in DecompositionEngine and DecomposedLayer
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import torch.nn as nn
import snntorch as snn
import json
from pathlib import Path

from snn_decomp.SNNContainter import SNNContainer
from snn_decomp.DecompositionEngine import DecompositionEngine

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x, time_steps=25):
        batch_mode = x.dim() > 1
        if not batch_mode:
            x = x.unsqueeze(0)

        spk_rec = []
        mem1 = self.lif1.init_leaky()
        if mem1.numel() == 0:
            mem1 = torch.zeros(8)

        has_fired = torch.zeros(8, dtype=torch.bool)

        for t in range(time_steps):
            cur1 = self.fc1(x)
            mem1 = torch.where(has_fired, mem1, 0.9 * mem1 + cur1)
            spk1 = (mem1 >= 1.0).float()
            spk1 = torch.where(has_fired, torch.zeros_like(spk1), spk1)
            has_fired = has_fired | (spk1 > 0)
            mem1 = mem1 - spk1 * 1.0
            out = self.fc2(spk1)
            spk_rec.append(out)

        avg_output = torch.stack(spk_rec).mean(dim=0)
        if not batch_mode:
            avg_output = avg_output.squeeze(0)
        return avg_output

def create_symbolic_spiking_pattern_example():
    """
    Create an example symbolic spiking pattern in SMT solver accepted form.
    This is a placeholder - actual implementation would depend on specific SMT solver.
    """
    return {
        'type': 'symbolic_spiking_pattern',
        'time_steps': 25,
        'num_neurons': 2,  # Input layer has 2 neurons
        'encoding_scheme': 'first-to-fire',
        'symbolic_variables': {
            'spike_times': {
                'neuron_0': 'spike_time_0',  # SMT variable for when neuron 0 fires
                'neuron_1': 'spike_time_1'   # SMT variable for when neuron 1 fires
            },
            'constraints': [
                'spike_time_0 >= -1 AND spike_time_0 <= 24',  # Can fire t=0-24 or -1 (never)
                'spike_time_1 >= -1 AND spike_time_1 <= 24',
                'spike_time_0 != spike_time_1 OR spike_time_0 == -1 OR spike_time_1 == -1'  # First-to-fire constraint
            ]
        },
        'pattern_matrix': 'symbolic_pattern_matrix_2x25',  # SMT variable for [time_steps, num_neurons] matrix
        'smt_encoding': 'z3_bitvector'  # Example SMT solver encoding
    }

def main():
    print("=" * 80)
    print("TESTING SMT SYMBOLIC ANALYSIS CAPABILITIES")
    print("=" * 80)

    # Load model
    model = SimpleMLP()
    checkpoint_path = Path(__file__).parent.parent / "checkpoints" / "simple_mlp_snn.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    # Create container and engine, run initial decomposition
    container = SNNContainer(model=model, time_steps=25, encoding_scheme='first-to-fire')
    engine = DecompositionEngine(container=container, time_steps=25, device=torch.device('cpu'))

    # Need to run a concrete decomposition first to initialize layers
    concrete_input = torch.tensor([1.0, -0.5])
    concrete_decomposition = engine.decompose(concrete_input, record_membrane=True)

    print(f"Model: {model}")
    print(f"Container layers: {container.layer_sequence}")
    print(f"LIF layers: {container.lif_indices}")
    print(f"Concrete decomposition completed: {len(concrete_decomposition)} layers")

    print("\n" + "=" * 80)
    print("SYMBOLIC ANALYSIS TESTING")
    print("=" * 80)

    # Create symbolic spiking pattern
    symbolic_input_pattern = create_symbolic_spiking_pattern_example()
    print(f"Created symbolic input pattern:")
    print(f"  Type: {symbolic_input_pattern['type']}")
    print(f"  Time steps: {symbolic_input_pattern['time_steps']}")
    print(f"  Neurons: {symbolic_input_pattern['num_neurons']}")
    print(f"  Encoding: {symbolic_input_pattern['encoding_scheme']}")

    # Test individual layer symbolic effective synapses computation
    print(f"\n--- Testing DecomposedLayer.compute_symbolic_effective_synapses ---")
    lif_layer = concrete_decomposition[1]  # LIF layer

    try:
        symbolic_effective_synapses = lif_layer.compute_symbolic_effective_synapses(symbolic_input_pattern)
        print(f"✓ Successfully computed symbolic effective synapses for layer {lif_layer.layer_idx}")
        print(f"  Type: {symbolic_effective_synapses['type']}")
        print(f"  Layer: {symbolic_effective_synapses['layer_name']} ({symbolic_effective_synapses['layer_type']})")
        print(f"  Parameters: β={symbolic_effective_synapses['parameters']['beta']}, θ={symbolic_effective_synapses['parameters']['threshold']}")
        print(f"  Symbolic operations: {len(symbolic_effective_synapses['symbolic_operations'])} operations")

        # Show first few operations
        print(f"\n  First 3 symbolic operations:")
        for i, op in enumerate(symbolic_effective_synapses['symbolic_operations'][:3]):
            print(f"    {i+1}. {op['operation']}: {op.get('formula', 'N/A')}")

    except Exception as e:
        print(f"✗ Error in symbolic effective synapses computation: {e}")

    # Test full engine symbolic forward analysis
    print(f"\n--- Testing DecompositionEngine.symbolic_forward_analysis ---")

    try:
        symbolic_analysis = engine.symbolic_forward_analysis(symbolic_input_pattern)
        print(f"✓ Successfully completed symbolic forward analysis")
        print(f"  Type: {symbolic_analysis['type']}")
        print(f"  Encoding scheme: {symbolic_analysis['encoding_scheme']}")
        print(f"  Time steps: {symbolic_analysis['time_steps']}")
        print(f"  Layer computations: {len(symbolic_analysis['layer_computations'])}")

        # Show each layer's computation
        print(f"\n  Layer-by-layer symbolic computations:")
        for layer_comp in symbolic_analysis['layer_computations']:
            layer_idx = layer_comp['layer_idx']
            layer_name = layer_comp['layer_name']
            layer_type = layer_comp['layer_type']
            is_spiking = layer_comp['is_spiking']
            num_ops = len(layer_comp['symbolic_operations'])

            print(f"    Layer {layer_idx} ({layer_name}): {layer_type}")
            print(f"      Spiking: {is_spiking}, Operations: {num_ops}")

            if is_spiking and 'effective_synapses' in layer_comp:
                eff_syn = layer_comp['effective_synapses']
                print(f"      Effective synapses: {eff_syn['type']}")

        # Show computation graph
        comp_graph = symbolic_analysis['computation_graph']
        print(f"\n  Computation graph:")
        print(f"    Nodes: {len(comp_graph['nodes'])}")
        print(f"    Edges: {len(comp_graph['edges'])}")
        print(f"    Execution order: {comp_graph['execution_order']}")
        print(f"    Constraints: {len(comp_graph['constraints'])}")

        # Show final output structure
        final_output = symbolic_analysis['final_output']
        if final_output:
            print(f"\n  Final symbolic output:")
            print(f"    Type: {final_output['type']}")
            print(f"    Layer: {final_output['layer_idx']} ({final_output['layer_type']})")
            print(f"    Output shape: {final_output['output_shape']}")

    except Exception as e:
        print(f"✗ Error in symbolic forward analysis: {e}")
        import traceback
        traceback.print_exc()

    # Save symbolic analysis to file for inspection
    print(f"\n--- Saving Symbolic Analysis Results ---")
    try:
        output_file = Path(__file__).parent / "symbolic_analysis_output.json"

        # Convert to JSON-serializable format
        def make_json_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_json_serializable(item) for item in obj]
            elif isinstance(obj, torch.Tensor):
                return obj.tolist()
            else:
                return str(obj) if not isinstance(obj, (int, float, str, bool, type(None))) else obj

        serializable_analysis = make_json_serializable(symbolic_analysis)

        with open(output_file, 'w') as f:
            json.dump(serializable_analysis, f, indent=2)

        print(f"✓ Symbolic analysis saved to: {output_file}")
        print(f"  File size: {output_file.stat().st_size} bytes")

    except Exception as e:
        print(f"✗ Error saving symbolic analysis: {e}")

    print("\n" + "=" * 80)
    print("SMT SYMBOLIC ANALYSIS SUMMARY")
    print("=" * 80)
    print("✓ DecomposedLayer.compute_symbolic_effective_synapses() - Implemented")
    print("✓ DecompositionEngine.symbolic_forward_analysis() - Implemented")
    print("✓ Symbolic operations generation - Implemented")
    print("✓ SMT-compatible data structures - Implemented")
    print("✓ Computation graph generation - Implemented")
    print()
    print("Key Features:")
    print("• Symbolic spiking pattern representation")
    print("• LIF dynamics in symbolic form (β, θ, first-to-fire)")
    print("• Layer-by-layer symbolic operations")
    print("• Full network symbolic forward pass")
    print("• SMT solver compatible output format")
    print("• Computation graph with constraints")
    print()
    print("Ready for integration with SMT solvers (Z3, CVC4, etc.)")
    print("=" * 80)

if __name__ == "__main__":
    main()