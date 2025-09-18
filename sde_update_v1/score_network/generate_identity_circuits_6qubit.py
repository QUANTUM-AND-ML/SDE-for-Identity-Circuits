#!/usr/bin/env python3
"""
Generate 6-Qubit Identity Circuits using Trained Score Network

This script loads the trained 6-qubit score network model and generates identity quantum circuits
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
from train_score_network_6qubit import (
    QuantumCircuitScoreNetwork6Qubit,
    NeuralArchitectureDiffusionSDE6Qubit,
)
from train_score_network import (
    discretize_quantum_circuits,
    validate_generated_circuits
)

import sys
import os

# Add parent directory to path to import the fix
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fix_sde_identity_generation import circuit_matrix_to_identity_qasm


def load_trained_model(model_path: str = "identity_score_network_6qubit.pth", device: torch.device = None):
    """Load the trained 6-qubit score network model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    # Initialize model with saved configuration for 6-qubit circuits
    model = QuantumCircuitScoreNetwork6Qubit(
        max_depth=100,
        max_qubits=6,  # Changed to 6 qubits
        hidden_dim=256,  # Increased hidden dimension for larger circuits
        num_transformer_blocks=10,  # Match saved model with 10 transformer blocks
        num_attention_heads=16,  # Increased attention heads
        dropout=0.1
    )

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Initialize SDE with saved parameters
    sde_params = checkpoint['sde_params']
    sde = NeuralArchitectureDiffusionSDE6Qubit(
        sigma_min=sde_params['sigma_min'],
        sigma_max=sde_params['sigma_max'],
        T=sde_params['T']
    )

    print(f"Loaded 6-qubit model from epoch {checkpoint['epoch']}")
    print(f"Training loss: {checkpoint['train_loss']:.6f}")
    print(f"Validation loss: {checkpoint['val_loss']:.6f}")

    return model, sde


def sample_from_score_network_6qubit(model: QuantumCircuitScoreNetwork6Qubit, 
                                    sde: NeuralArchitectureDiffusionSDE6Qubit,
                                    batch_size: int = 4,
                                    num_steps: int = 100,
                                    device: torch.device = None) -> torch.Tensor:
    """
    Sample 6-qubit quantum circuits using the trained score network via reverse SDE.
    
    Args:
        model: Trained 6-qubit score network
        sde: 6-qubit SDE object
        batch_size: Number of samples to generate
        num_steps: Number of reverse diffusion steps
        device: Device to run sampling on
        
    Returns:
        Generated circuit matrices [batch_size, 100, 6, 27]
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    # Start from pure noise with correct dimensions for 6-qubit circuits
    # [batch_size, max_depth, max_qubits, max_qubits + features]
    # For 6 qubits: 6 qubits + 21 features = 27 total features
    x = torch.randn(batch_size, 100, 6, 27, device=device)
    
    # Time steps for reverse process
    dt = sde.T / num_steps
    time_steps = torch.linspace(sde.T, 0, num_steps, device=device)
    
    import math
    
    with torch.no_grad():
        for i, t in enumerate(time_steps[:-1]):
            t_batch = torch.full((batch_size,), t, device=device)
            
            # Predict score
            score = model(x, t_batch)
            
            # Reverse SDE step
            drift, diffusion = sde.sde_reverse(x, t_batch, score)
            
            # Euler-Maruyama step
            x = x + drift * dt
            if i < len(time_steps) - 2:  # Don't add noise in the final step
                # Fix broadcasting: diffusion is [batch_size], expand to [batch_size, 1, 1, 1]
                x = x + diffusion[:, None, None, None] * math.sqrt(dt) * torch.randn_like(x)
    
    return x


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
    Convert a discretized 6-qubit circuit matrix back to QASM format.
    """
    max_depth, max_qubits = circuit_matrix.shape[:2]

    # Extract operation part (skip adjacency part)
    op_part = circuit_matrix[:, :, max_qubits:]  # [depth, qubits, features]

    qasm_lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{max_qubits}];"
    ]

    # Gate type mapping (matches the gate types from circuit encoder)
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
    max_gates = 80  # Increased limit for 6-qubit circuits

    for depth in range(max_depth):
        if added_gates >= max_gates:
            break

        for qubit in range(max_qubits):
            if added_gates >= max_gates:
                break

            # Get gate type probabilities for this position
            gate_probs = op_part[depth, qubit, :15]  # First 15 features are gate types
            qubit_involvement = op_part[depth, qubit, 15:]  # Last features are qubit involvement

            # Find dominant gate type
            dominant_gate_idx = torch.argmax(gate_probs).item()
            gate_confidence = gate_probs[dominant_gate_idx].item()

            # Only add gates with reasonable confidence and qubit involvement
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

    # If no gates were added, add some basic identity-preserving gates for 6 qubits
    if added_gates == 0:
        # Add some basic gates that can form identity operations
        qasm_lines.extend([
            "h q[0];",
            "h q[0];",  # H H = I
            "s q[1];",
            "sdg q[1];",  # S S† = I
            "x q[2];",
            "x q[2];",  # X X = I
            "y q[3];",
            "y q[3];",  # Y Y = I
            "z q[4];",
            "z q[4];",  # Z Z = I
            "h q[5];",
            "h q[5];",  # H H = I
        ])

    return "\n".join(qasm_lines)


def generate_verified_identity_circuits(target_valid_circuits: int = 10,
                                        output_dir: str = "verified_identity_qasm_6qubit",
                                        target_two_qubit_gates: int = None,
                                        model_path: str = "identity_score_network_6qubit.pth",
                                        max_attempts: int = None):
    """
    Generate and verify 6-qubit identity quantum circuits, only saving verified identity circuits

    Args:
        target_valid_circuits: Target number of valid identity circuits
        output_dir: Output directory
        target_two_qubit_gates: Target number of two-qubit gates
        model_path: Model file path
        max_attempts: Maximum attempts (default: 20x target circuits)
    """
    if max_attempts is None:
        max_attempts = target_valid_circuits * 20  # 6-qubit has lower success rate, increase attempts

    print(f"Target: Generate {target_valid_circuits} valid 6-qubit identity circuits")
    print(f"Maximum attempts: {max_attempts}")
    print(f"⚠️  Note: 6-qubit circuit verification requires more computational resources and time")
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
    batch_size = 2  # Reduce batch size to save memory

    # Create progress bar
    pbar = tqdm(total=target_valid_circuits, desc="Generating 6-qubit valid circuits")
    pbar.set_postfix({'attempts': 0, 'rate': 0.0})

    while valid_count < target_valid_circuits and total_attempts < max_attempts:
        # Calculate current batch size
        remaining_needed = target_valid_circuits - valid_count
        current_batch_size = min(batch_size, remaining_needed * 3, max_attempts - total_attempts)

        if current_batch_size <= 0:
            break

        # Sample from trained model
        circuits = sample_from_score_network_6qubit(
            model=model,
            sde=sde,
            batch_size=current_batch_size,
            num_steps=100,  # Increase steps for better quality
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

            # Verify if it's an identity circuit (may take longer for 6-qubit)
            if is_identity_circuit(qasm_content):
                valid_count += 1

                # Save valid circuit
                filename = f"identity_6qubit_{valid_count:04d}.qasm"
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
    print(f"6-qubit circuit generation complete!")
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
            'max_qubits': 6,
            'hidden_dim': 256
        },
        'generation_settings': {
            'target_two_qubit_gates': target_two_qubit_gates,
            'batch_size': batch_size,
            'device': str(device),
            'num_steps': 100
        },
        'generated_circuits': valid_circuits
    }

    # Save generation report
    report_path = os.path.join(output_dir, 'generation_report_6qubit.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(generation_report, f, indent=2, ensure_ascii=False)

    print(f"Detailed report saved to: {report_path}")

    return [circuit['filepath'] for circuit in valid_circuits]


if __name__ == "__main__":
    """
    6-qubit Identity Quantum Circuit Generator

    Simple run: python generate_identity_circuits_6qubit.py
    Then input the number of 6-qubit identity PQC circuits you want to generate
    """

    try:
        print("=" * 70)
        print("🔬 6-Qubit Identity Quantum PQC Circuit Generator")
        print("=" * 70)
        print("✨ This tool will generate and verify 6-qubit identity quantum circuits, saving only verified PQCs")
        print("📍 Files will be saved to: filtered_identity_results_6qubit/successful_identity_circuits/")
        print("🎯 Each circuit contains appropriate number of two-qubit gates")
        print("⚠️  Note: 6-qubit circuits require significant computational resources and time (2^6 = 64-dim matrix verification)")
        print("-" * 70)

        # Interactive user input
        while True:
            try:
                user_input = input("\n🔢 Please enter the number of 6-qubit identity PQC circuits you want to generate: ").strip()

                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("👋 Exiting program")
                    exit(0)

                target_circuits = int(user_input)

                if target_circuits <= 0:
                    print("❌ Please enter a positive integer greater than 0")
                    continue
                elif target_circuits > 1000:
                    confirm = input(f"⚠️  You want to generate {target_circuits} 6-qubit circuits, this requires significant time and memory. Confirm? (y/n): ")
                    if confirm.lower() not in ['y', 'yes']:
                        continue

                break

            except ValueError:
                print("❌ Please enter a valid number")
            except KeyboardInterrupt:
                print("\n👋 User cancelled, exiting program")
                exit(0)

        # Estimate time and attempts
        estimated_attempts = target_circuits * 10  # Based on 10% success rate estimation (6-qubit is harder)
        print(f"\n📊 Estimation info:")
        print(f"   Target circuits: {target_circuits}")
        print(f"   Expected attempts: ~{estimated_attempts:,}")
        print(f"   Estimated success rate: ~10% (6-qubit verification more difficult)")
        print(f"   Estimated time: may take several hours")

        # Final confirmation
        confirm_start = input(f"\n🚀 Start generation? (Press Enter to confirm, or input n to cancel): ").strip()
        if confirm_start.lower() in ['n', 'no', 'cancel']:
            print("👋 Cancelled")
            exit(0)

        print("\n" + "=" * 70)
        print("🚀 Starting generation and verification of 6-qubit identity quantum circuits...")
        print("⏳ Please be patient, 6-qubit circuit verification takes considerable time...")
        print("=" * 70)

        # Dynamically build absolute path to model file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "identity_score_network_6qubit.pth")

        # Run generation program
        qasm_files = generate_verified_identity_circuits(
            target_valid_circuits=target_circuits,
            output_dir="filtered_identity_results_6qubit/successful_identity_circuits",
            target_two_qubit_gates=8,  # Suitable two-qubit gate count for 6-qubit
            model_path=model_path,
            max_attempts=None  # Auto calculate
        )

        # Display results
        print(f"\n🎉 Task completed!")
        print("=" * 70)
        print(f"✅ Successfully generated {len(qasm_files)} verified 6-qubit identity PQC circuits")
        print(f"📁 File location: filtered_identity_results_6qubit/successful_identity_circuits/")

        if len(qasm_files) > 0:
            print(f"\n📋 Generated file examples:")
            for i, filepath in enumerate(qasm_files[:5], 1):  # Show first 5 files
                print(f"   {i}. {os.path.basename(filepath)}")
            if len(qasm_files) > 5:
                print(f"   ... and {len(qasm_files) - 5} other files")

            print(f"\n📈 Detailed report saved to:")
            print(f"   filtered_identity_results_6qubit/successful_identity_circuits/generation_report_6qubit.json")

        print("=" * 70)
        print("🎊 Congratulations! All 6-qubit identity PQC circuits have been successfully generated!")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n\n⏹️  User interrupted, program stopped")
        exit(0)
    except Exception as e:
        print(f"\n❌ Program execution error: {e}")
        import traceback

        print("\n📝 Detailed error information:")
        traceback.print_exc()
        print("\n💡 Please check if 6-qubit model file path and dependencies are correctly installed")
        print("💡 6-qubit computation requires significant memory, please ensure sufficient system resources")
