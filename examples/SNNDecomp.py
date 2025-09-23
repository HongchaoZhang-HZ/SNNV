#!/usr/bin/env python3
"""
SNN Decomposition Tool

This script demonstrates how to use SNNContainer to load and analyze SNN models.
It extracts architecture, identifies LIF layers, and exports mathematical parameters.

Usage:
    python SNNDecomp.py --model path/to/model.pth [OPTIONS]

Important:
    - Use .pth files (state_dict) for SNN models
    - .pt files cannot save SNNs with surrogate gradients (unpicklable)
    - Companion info file (e.g., conv_snn_info.pt) needed for architecture

Examples:
    # Basic usage with model file
    python SNNDecomp.py --model trained_snn.pth

    # Specify encoding scheme and time steps
    python SNNDecomp.py --model trained_snn.pth --encoding rate-coding --steps 50

    # Save mathematical parameters to file
    python SNNDecomp.py --model trained_snn.pth --output params.json
"""

import sys
import os
import argparse
import json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from snn_decomp import SNNContainer


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="SNN Decomposition Tool - Extract and analyze SNN architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
    %(prog)s --model trained_snn.pt
    %(prog)s --model trained_snn.pt --encoding rate-coding --steps 50
    %(prog)s --model trained_snn.pt --output params.json --verbose
        """
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='Path to the saved SNN model file (.pth recommended for SNNs)'
    )

    parser.add_argument(
        '--encoding', '-e',
        type=str,
        default='first-to-fire',
        choices=['first-to-fire', 'rate-coding', 'temporal-coding'],
        help='Spike encoding scheme (default: first-to-fire)'
    )

    parser.add_argument(
        '--steps', '-s',
        type=int,
        default=None,
        help='Number of simulation time steps (optional)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output file path to save mathematical parameters (JSON format)'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print detailed architecture information'
    )

    parser.add_argument(
        '--show-params',
        action='store_true',
        help='Display layer parameters (weights, biases, etc.)'
    )

    return parser.parse_args()


def main():
    """Main function to run SNN decomposition."""
    args = parse_arguments()

    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)

    print(f"Loading SNN model from: {args.model}")
    print(f"Encoding scheme: {args.encoding}")
    if args.steps:
        print(f"Time steps: {args.steps}")

    try:
        container = SNNContainer(
            model=args.model,
            encoding_scheme=args.encoding,
            time_steps=args.steps
        )

        print("\n" + "="*60)
        print(container)
        print("="*60)

        lif_layers = container.get_lif_layers()
        print(f"\n=� Found {len(lif_layers)} LIF/spiking layers:")
        for idx, layer_info in lif_layers.items():
            print(f"  - Layer {idx}: {layer_info['name']} (type: {layer_info['type']})")
            if args.show_params and layer_info['params']:
                print(f"    Parameters: {layer_info['params']}")

        if args.verbose:
            print("\n=� Full Layer Details:")
            for idx in container:
                layer = container[idx]
                print(f"\n  Layer {idx}:")
                print(f"    Name: {layer['name']}")
                print(f"    Type: {layer['type']}")
                print(f"    Is Spiking: {layer['is_spiking']}")
                if args.show_params and layer['params']:
                    for key, value in layer['params'].items():
                        if key in ['weight', 'bias']:
                            print(f"    {key}: Tensor{tuple(value.shape)}")
                        else:
                            print(f"    {key}: {value}")

        math_params = container.get_mathematical_params()

        if args.output:
            output_path = Path(args.output)
            print(f"\n=� Saving mathematical parameters to: {output_path}")

            serialized_params = {
                'encoding_scheme': math_params['encoding_scheme'],
                'time_steps': math_params['time_steps'],
                'num_layers': math_params['num_layers'],
                'num_lif_layers': math_params['num_lif_layers'],
                'layers': []
            }

            for layer in math_params['layers']:
                layer_dict = {
                    'index': layer['index'],
                    'name': layer['name'],
                    'type': layer['type'],
                    'is_spiking': layer['is_spiking'],
                    'params': {}
                }

                for key, value in layer['params'].items():
                    if hasattr(value, 'tolist'):
                        layer_dict['params'][key] = value.tolist()
                    else:
                        layer_dict['params'][key] = value

                serialized_params['layers'].append(layer_dict)

            with open(output_path, 'w') as f:
                json.dump(serialized_params, f, indent=2)

            print(f" Successfully saved parameters")

        print("\n( Decomposition complete!")

    except Exception as e:
        print(f"\nL Error during decomposition: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()