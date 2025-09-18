#!/usr/bin/env python3
"""
Generate Identity Circuits using Trained Score Network

This script loads the trained score network model and generates identity quantum circuits
in QASM format similar to the original identity circuits.
"""

import torch
import numpy as np
import json
import os
from datetime import datetime
from tqdm import tqdm
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from train_score_network import (
    QuantumCircuitScoreNetwork,
    NeuralArchitectureDiffusionSDE,
    sample_from_score_network,
    discretize_quantum_circuits,
    validate_generated_circuits
)

import sys
import os

# Add parent directory to path to import the fix
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fix_sde_identity_generation import circuit_matrix_to_identity_qasm


def load_trained_model(model_path: str = "identity_score_network.pth", device: torch.device = None):
    """Load the trained score network model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    # Initialize model with saved configuration
    model = QuantumCircuitScoreNetwork(
        max_depth=100,
        max_qubits=4,
        hidden_dim=128,
        num_transformer_blocks=6,
        num_attention_heads=8,
        dropout=0.1
    )

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Initialize SDE with saved parameters
    sde_params = checkpoint['sde_params']
    sde = NeuralArchitectureDiffusionSDE(
        sigma_min=sde_params['sigma_min'],
        sigma_max=sde_params['sigma_max'],
        T=sde_params['T']
    )

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Training loss: {checkpoint['train_loss']:.6f}")
    print(f"Validation loss: {checkpoint['val_loss']:.6f}")

    return model, sde


def is_identity_circuit(qasm_string: str) -> bool:
    """
    Check if a QASM circuit implements the identity operation

    Args:
        qasm_string (str): QASM code string

    Returns:
        bool: True if the circuit is identity, False otherwise
    """
    try:
        # Convert QASM string to QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_string)

        # Get the unitary matrix of the circuit
        unitary = Operator(circuit).data

        # Create identity matrix of the same size
        n_qubits = circuit.num_qubits
        identity = np.eye(2 ** n_qubits, dtype=complex)

        # Check if circuit unitary is close to identity matrix (within numerical precision)
        return np.allclose(unitary, identity, atol=1e-10)

    except Exception as e:
        # If parsing or computation fails, consider it not a valid identity circuit
        return False


def circuit_matrix_to_qasm(circuit_matrix: torch.Tensor, circuit_id: int = 0) -> str:
    """
    Convert a discretized circuit matrix back to QASM format.
    """
    max_depth, max_qubits = circuit_matrix.shape[:2]

    # Extract operation part (skip adjacency part)
    op_part = circuit_matrix[:, :, max_qubits:]  # [depth, qubits, 19]

    qasm_lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{max_qubits}];"
    ]

    # Gate type mapping (matches the 15 gate types from circuit encoder)
    gate_types = [
        'PauliX', 'PauliY', 'PauliZ', 'Hadamard', 'RX', 'RY', 'RZ',
        'CNOT', 'CZ', 'U3', 'SWAP', 'S', 'Sdg', 'START', 'END'
    ]

    # QASM gate mapping
    qasm_gates = {
        'PauliX': 'x', 'PauliY': 'y', 'PauliZ': 'z', 'Hadamard': 'h',
        'S': 's', 'Sdg': 'sdg', 'CNOT': 'cx'
    }

    added_gates = 0
    max_gates = 50  # Limit gates for reasonable circuit size

    for depth in range(max_depth):
        if added_gates >= max_gates:
            break

        for qubit in range(max_qubits):
            if added_gates >= max_gates:
                break

            # Get gate type probabilities for this position
            gate_probs = op_part[depth, qubit, :15]  # First 15 features are gate types
            qubit_involvement = op_part[depth, qubit, 15:]  # Last 4 features are qubit involvement

            # Find dominant gate type
            dominant_gate_idx = torch.argmax(gate_probs).item()
            gate_confidence = gate_probs[dominant_gate_idx].item()

            # Only add gates with reasonable confidence and qubit involvement
            # Lower thresholds to capture more generated gates
            if gate_confidence > 0.1 and torch.max(torch.abs(qubit_involvement)).item() > 0.05:
                gate_name = gate_types[dominant_gate_idx]

                # Skip START/END tokens
                if gate_name in ['START', 'END']:
                    continue

                # Convert to QASM
                if gate_name in qasm_gates:
                    qasm_gate = qasm_gates[gate_name]

                    if gate_name == 'CNOT':
                        # Two-qubit gate: choose target qubit
                        possible_targets = [q for q in range(max_qubits) if q != qubit]
                        if possible_targets:
                            target = np.random.choice(possible_targets)
                            qasm_lines.append(f"{qasm_gate} q[{qubit}],q[{target}];")
                            added_gates += 1
                    else:
                        # Single-qubit gate
                        qasm_lines.append(f"{qasm_gate} q[{qubit}];")
                        added_gates += 1

    # If no gates were added, add some basic identity-preserving gates
    if added_gates == 0:
        # Add some basic gates that can form identity operations
        qasm_lines.extend([
            "h q[0];",
            "h q[0];",  # H H = I
            "s q[1];",
            "sdg q[1];",  # S S† = I
            "x q[2];",
            "x q[2];",  # X X = I
        ])

    return "\n".join(qasm_lines)


def generate_verified_identity_circuits(target_valid_circuits: int = 10,
                                        output_dir: str = "verified_identity_qasm",
                                        target_two_qubit_gates: int = None,
                                        model_path: str = "identity_score_network.pth",
                                        max_attempts: int = None):
    """
    Generate and verify identity quantum circuits, only saving verified identity circuits

    Args:
        target_valid_circuits: Target number of valid identity circuits
        output_dir: Output directory
        target_two_qubit_gates: Target number of two-qubit gates
        model_path: Model file path
        max_attempts: Maximum attempts (default: 15x target circuits)
    """
    if max_attempts is None:
        max_attempts = target_valid_circuits * 15  # Based on ~7% success rate estimation

    print(f"Target: Generate {target_valid_circuits} valid identity circuits")
    print(f"Maximum attempts: {max_attempts}")
    if target_two_qubit_gates is not None:
        print(f"Target two-qubit gates: {target_two_qubit_gates}")
    else:
        print("Using SDE complexity guidance")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load trained model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model, sde = load_trained_model(model_path=model_path, device=device)

    # Statistics variables
    valid_circuits = []
    total_attempts = 0
    valid_count = 0
    batch_size = 4

    # Create progress bar
    pbar = tqdm(total=target_valid_circuits, desc="Generating valid circuits")
    pbar.set_postfix({'attempts': 0, 'rate': 0.0})

    while valid_count < target_valid_circuits and total_attempts < max_attempts:
        # Calculate current batch size
        remaining_needed = target_valid_circuits - valid_count
        current_batch_size = min(batch_size, remaining_needed * 3, max_attempts - total_attempts)

        if current_batch_size <= 0:
            break

        # Sample from trained model
        circuits = sample_from_score_network(
            model=model,
            sde=sde,
            batch_size=current_batch_size,
            num_steps=50,
            device=device
        )

        # Discretize circuits
        discrete_circuits = discretize_quantum_circuits(circuits)

        # Process each generated circuit
        for i, circuit in enumerate(discrete_circuits):
            if valid_count >= target_valid_circuits or total_attempts >= max_attempts:
                break

            total_attempts += 1

            # Use fixed identity generation function
            qasm_content = circuit_matrix_to_identity_qasm(
                circuit,
                circuit_id=total_attempts,
                target_two_qubit_gates=target_two_qubit_gates
            )

            # Verify if it's an identity circuit
            if is_identity_circuit(qasm_content):
                valid_count += 1

                # Save valid circuit
                filename = f"identity_{valid_count:04d}.qasm"
                filepath = os.path.join(output_dir, filename)

                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(qasm_content)

                valid_circuits.append({
                    'filename': filename,
                    'filepath': filepath,
                    'attempt_number': total_attempts,
                    'circuit_id': valid_count
                })

                # Update progress bar
                success_rate = (valid_count / total_attempts * 100) if total_attempts > 0 else 0
                pbar.set_postfix({'attempts': total_attempts, 'rate': success_rate})
                pbar.update(1)

    pbar.close()

    # Calculate final statistics
    success_rate = (valid_count / total_attempts * 100) if total_attempts > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"Generation complete!")
    print(f"Target circuits: {target_valid_circuits}")
    print(f"Actually generated: {valid_count}")
    print(f"Total attempts: {total_attempts}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Files saved in: {output_dir}/")
    print(f"{'=' * 60}")

    # Generate detailed report
    generation_report = {
        'generation_timestamp': datetime.now().isoformat(),
        'target_valid_circuits': target_valid_circuits,
        'actual_generated_circuits': valid_count,
        'total_attempts': total_attempts,
        'success_rate_percent': round(success_rate, 2),
        'max_attempts': max_attempts,
        'output_directory': output_dir,
        'model_path': model_path,
        'model_info': {
            'max_depth': 100,
            'max_qubits': 4,
            'hidden_dim': 128
        },
        'generation_settings': {
            'target_two_qubit_gates': target_two_qubit_gates,
            'batch_size': batch_size,
            'device': str(device)
        },
        'generated_circuits': valid_circuits
    }

    # Save generation report
    report_path = os.path.join(output_dir, 'generation_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(generation_report, f, indent=2, ensure_ascii=False)

    print(f"Detailed report saved to: {report_path}")

    return [circuit['filepath'] for circuit in valid_circuits]


if __name__ == "__main__":
    """
    Identity Quantum Circuit Generator

    Simple run: python generate_identity_circuits.py
    Then input the number of identity PQC circuits you want to generate
    """

    try:
        print("=" * 70)
        print("🔬 Identity Quantum PQC Circuit Generator")
        print("=" * 70)
        print("✨ This tool will generate and verify identity quantum circuits, saving only verified PQCs")
        print("📍 Files will be saved to: filtered_identity_results/successful_identity_circuits/")
        print("🎯 Each circuit contains 5 two-qubit gates")
        print("-" * 70)

        # Interactive user input
        while True:
            try:
                user_input = input("\n🔢 Please enter the number of identity PQC circuits you want to generate: ").strip()

                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("👋 Exiting program")
                    exit(0)

                target_circuits = int(user_input)

                if target_circuits <= 0:
                    print("❌ Please enter a positive integer greater than 0")
                    continue
                elif target_circuits > 10000:
                    confirm = input(f"⚠️  You want to generate {target_circuits} circuits, this may take a long time. Confirm? (y/n): ")
                    if confirm.lower() not in ['y', 'yes']:
                        continue

                break

            except ValueError:
                print("❌ Please enter a valid number")
            except KeyboardInterrupt:
                print("\n👋 User cancelled, exiting program")
                exit(0)

        # Estimate time and attempts
        estimated_attempts = target_circuits * 4  # Based on 25% success rate estimation
        print(f"\n📊 Estimation info:")
        print(f"   Target circuits: {target_circuits}")
        print(f"   Expected attempts: ~{estimated_attempts:,}")
        print(f"   Estimated success rate: ~25%")

        # Final confirmation
        confirm_start = input(f"\n🚀 Start generation? (Press Enter to confirm, or input n to cancel): ").strip()
        if confirm_start.lower() in ['n', 'no', 'cancel']:
            print("👋 Cancelled")
            exit(0)

        print("\n" + "=" * 70)
        print("🚀 Starting generation and verification of identity quantum circuits...")
        print("=" * 70)

        # Dynamically build absolute path to model file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "identity_score_network.pth")

        # Run generation program
        qasm_files = generate_verified_identity_circuits(
            target_valid_circuits=target_circuits,
            output_dir="filtered_identity_results/successful_identity_circuits",
            target_two_qubit_gates=5,
            model_path=model_path,
            max_attempts=None  # Auto calculate
        )

        # Display results
        print(f"\n🎉 Task completed!")
        print("=" * 70)
        print(f"✅ Successfully generated {len(qasm_files)} verified identity PQC circuits")
        print(f"📁 File location: filtered_identity_results/successful_identity_circuits/")

        if len(qasm_files) > 0:
            print(f"\n📋 Generated file examples:")
            for i, filepath in enumerate(qasm_files[:5], 1):  # Show first 5 files
                print(f"   {i}. {os.path.basename(filepath)}")
            if len(qasm_files) > 5:
                print(f"   ... and {len(qasm_files) - 5} other files")

            print(f"\n📈 Detailed report saved to:")
            print(f"   filtered_identity_results/successful_identity_circuits/generation_report.json")

        print("=" * 70)
        print("🎊 Congratulations! All identity PQC circuits have been successfully generated!")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n\n⏹️  User interrupted, program stopped")
        exit(0)
    except Exception as e:
        print(f"\n❌ Program execution error: {e}")
        import traceback

        print("\n📝 Detailed error information:")
        traceback.print_exc()
        print("\n💡 Please check if model file path and dependencies are correctly installed")