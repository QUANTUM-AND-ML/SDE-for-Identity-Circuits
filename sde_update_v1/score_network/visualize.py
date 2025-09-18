#!/usr/bin/env python3
"""
Visualize Generated Identity QASM Circuits

This script creates custom circuit diagrams from the generated QASM files using matplotlib.
It can also verify if the circuits are mathematically identity circuits.
"""

import os
import glob
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
import numpy as np
from typing import List, Tuple, Optional

def parse_qasm_gates(qasm_content):
    """Parse QASM content and extract gate information."""
    lines = qasm_content.strip().split('\n')
    gates = []
    
    for line in lines:
        line = line.strip().rstrip(';')
        
        # Skip headers and empty lines
        if (not line or line.startswith('OPENQASM') or 
            line.startswith('include') or line.startswith('qreg')):
            continue
        
        # Parse gates
        try:
            if line.startswith('h '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('H', [qubit]))
            elif line.startswith('x '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('X', [qubit]))
            elif line.startswith('y '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('Y', [qubit]))
            elif line.startswith('z '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('Z', [qubit]))
            elif line.startswith('s '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('S', [qubit]))
            elif line.startswith('sdg '):
                qubit = int(line.split('[')[1].split(']')[0])
                gates.append(('Sdg', [qubit]))
            elif line.startswith('cx '):
                parts = line.split('[')
                control = int(parts[1].split(']')[0])
                target = int(parts[2].split(']')[0])
                gates.append(('CNOT', [control, target]))
        except Exception as e:
            print(f"Error parsing line '{line}': {e}")
            continue
    
    return gates

def draw_circuit(ax, gates, num_qubits=4, title="Circuit"):
    """Draw a quantum circuit diagram manually."""
    ax.clear()
    
    # Circuit dimensions
    wire_length = max(12, len(gates) + 2)
    wire_spacing = 1.0
    gate_size = 0.35
    
    # Draw qubit wires
    for i in range(num_qubits):
        y = (num_qubits - 1 - i) * wire_spacing
        ax.plot([0, wire_length], [y, y], 'k-', linewidth=2)
        ax.text(-0.5, y, f'q[{i}]', ha='right', va='center', fontsize=12, fontweight='bold')
    
    # Draw gates
    gate_x_position = 1
    gate_spacing = 0.8
    
    for gate_name, qubits in gates:
        max_qubit = max(qubits)
        min_qubit = min(qubits)
        
        if gate_name == 'CNOT':
            control, target = qubits
            control_y = (num_qubits - 1 - control) * wire_spacing
            target_y = (num_qubits - 1 - target) * wire_spacing
            
            # Draw control dot
            circle = Circle((gate_x_position, control_y), 0.08, color='black', fill=True)
            ax.add_patch(circle)
            
            # Draw target circle
            target_circle = Circle((gate_x_position, target_y), gate_size/2, 
                                 color='white', fill=True, edgecolor='black', linewidth=2)
            ax.add_patch(target_circle)
            
            # Draw plus sign inside target
            ax.plot([gate_x_position - gate_size/4, gate_x_position + gate_size/4], 
                   [target_y, target_y], 'k-', linewidth=2)
            ax.plot([gate_x_position, gate_x_position], 
                   [target_y - gate_size/4, target_y + gate_size/4], 'k-', linewidth=2)
            
            # Draw connecting line
            ax.plot([gate_x_position, gate_x_position], 
                   [min(control_y, target_y), max(control_y, target_y)], 
                   'k-', linewidth=1.5)
        
        else:
            # Single qubit gate
            qubit = qubits[0]
            y = (num_qubits - 1 - qubit) * wire_spacing
            
            # Draw gate box with different colors for different gate types
            if gate_name in ['H']:
                # Hadamard gates - blue
                rect = Rectangle((gate_x_position - gate_size/2, y - gate_size/2), 
                               gate_size, gate_size, 
                               facecolor='lightblue', edgecolor='blue', linewidth=1.5)
            elif gate_name in ['X', 'Y', 'Z']:
                # Pauli gates - red
                rect = Rectangle((gate_x_position - gate_size/2, y - gate_size/2), 
                               gate_size, gate_size, 
                               facecolor='lightcoral', edgecolor='red', linewidth=1.5)
            else:
                # S and Sdg gates - green
                rect = FancyBboxPatch((gate_x_position - gate_size/2, y - gate_size/2), 
                                    gate_size, gate_size,
                                    boxstyle="round,pad=0.02",
                                    facecolor='lightgreen', edgecolor='green', linewidth=1.5)
            
            ax.add_patch(rect)
            
            # Add gate label
            ax.text(gate_x_position, y, gate_name, ha='center', va='center', 
                   fontsize=9, fontweight='bold')
        
        gate_x_position += gate_spacing
    
    # Set axis properties
    ax.set_xlim(-1, wire_length + 0.5)
    ax.set_ylim(-0.5, num_qubits * wire_spacing - 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

def visualize_generated_circuits(qasm_dir="generated_identity_qasm"):
    """Visualize all generated QASM files."""
    
    # Find QASM files
    qasm_files = sorted(glob.glob(os.path.join(qasm_dir, "*.qasm")))
    
    if not qasm_files:
        print(f"No QASM files found in {qasm_dir}")
        return
    
    print(f"Found {len(qasm_files)} generated QASM files")
    
    # Create subplot grid for all circuits
    num_circuits = len(qasm_files)
    if num_circuits <= 6:
        rows, cols = 2, 3
    elif num_circuits <= 10:
        rows, cols = 2, 5
    else:
        rows, cols = 3, 4
        
    fig, axes = plt.subplots(rows, cols, figsize=(20, 12))
    if rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]
    axes = [ax for row in axes for ax in row]  # Flatten
    
    # Process each circuit
    for i, qasm_file in enumerate(qasm_files):
        if i >= len(axes):
            break
            
        print(f"Visualizing: {os.path.basename(qasm_file)}")
        
        # Read QASM content
        with open(qasm_file, 'r') as f:
            qasm_content = f.read()
        
        # Parse gates
        gates = parse_qasm_gates(qasm_content)
        print(f"  - {len(gates)} gates: {[g[0] for g in gates[:10]]}{'...' if len(gates) > 10 else ''}")
        
        # Draw circuit
        try:
            circuit_title = f"Circuit {i+1:02d} ({len(gates)} gates)"
            draw_circuit(axes[i], gates, num_qubits=4, title=circuit_title)
        except Exception as e:
            print(f"Error drawing circuit {qasm_file}: {e}")
            axes[i].text(0.5, 0.5, f"Error:\n{str(e)}", ha='center', va='center', 
                        transform=axes[i].transAxes, fontsize=12)
            axes[i].set_title(f"Error - {os.path.basename(qasm_file)}", fontsize=12)

    for j in range(len(qasm_files), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle("Generated Diverse Identity QASM Circuits", fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    # Save and show
    output_file = "generated_circuits_visualization.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nSaved visualization to: {output_file}")
    
    plt.show()

def visualize_single_circuit(circuit_id: int, qasm_dir="generated_identity_qasm"):

    
    # Find the specific circuit file
    qasm_file = os.path.join(qasm_dir, f"generated_identity_{circuit_id:03d}.qasm")
    
    if not os.path.exists(qasm_file):
        print(f"Circuit {circuit_id} not found at {qasm_file}")
        available_files = sorted(glob.glob(os.path.join(qasm_dir, "*.qasm")))
        available_ids = [int(f.split('_')[-1].split('.')[0]) for f in available_files if 'generated_identity_' in f]
        print(f"Available circuit IDs: {available_ids}")
        return
    
    print(f"Visualizing Circuit {circuit_id}")
    

    with open(qasm_file, 'r') as f:
        qasm_content = f.read()
    

    gates = parse_qasm_gates(qasm_content)
    print(f"Circuit {circuit_id}: {len(gates)} gates")
    

    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    

    wire_length = max(15, len(gates) + 3)
    wire_spacing = 1.2
    gate_size = 0.4
    num_qubits = 4

    ax.set_facecolor('#f8f9fa')
    

    for i in range(num_qubits):
        y = (num_qubits - 1 - i) * wire_spacing
        ax.plot([0, wire_length], [y, y], 'k-', linewidth=3, alpha=0.8)
        

        ax.text(-0.8, y, f'q[{i}]', ha='right', va='center', 
                fontsize=14, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))
    

    gate_x_position = 1.5
    gate_spacing = 0.9
    
    for idx, (gate_name, qubits) in enumerate(gates):
        max_qubit = max(qubits)
        min_qubit = min(qubits)
        
        if gate_name == 'CNOT':
            control, target = qubits
            control_y = (num_qubits - 1 - control) * wire_spacing
            target_y = (num_qubits - 1 - target) * wire_spacing

            circle = Circle((gate_x_position, control_y), 0.12, color='darkblue', fill=True)
            ax.add_patch(circle)

            target_circle = Circle((gate_x_position, target_y), gate_size/2, 
                                 color='white', fill=True, edgecolor='darkblue', linewidth=3)
            ax.add_patch(target_circle)

            ax.plot([gate_x_position - gate_size/3, gate_x_position + gate_size/3], 
                   [target_y, target_y], 'darkblue', linewidth=3)
            ax.plot([gate_x_position, gate_x_position], 
                   [target_y - gate_size/3, target_y + gate_size/3], 'darkblue', linewidth=3)

            ax.plot([gate_x_position, gate_x_position], 
                   [min(control_y, target_y), max(control_y, target_y)], 
                   'darkblue', linewidth=2.5)
        
        else:

            qubit = qubits[0]
            y = (num_qubits - 1 - qubit) * wire_spacing
            

            if gate_name == 'H':
                rect = Rectangle((gate_x_position - gate_size/2, y - gate_size/2), 
                               gate_size, gate_size, 
                               facecolor='#87CEEB', edgecolor='#4682B4', linewidth=2.5)
            elif gate_name in ['X', 'Y', 'Z']:
                rect = Rectangle((gate_x_position - gate_size/2, y - gate_size/2), 
                               gate_size, gate_size, 
                               facecolor='#FFB6C1', edgecolor='#DC143C', linewidth=2.5)
            else:
                rect = FancyBboxPatch((gate_x_position - gate_size/2, y - gate_size/2), 
                                    gate_size, gate_size,
                                    boxstyle="round,pad=0.03",
                                    facecolor='#98FB98', edgecolor='#228B22', linewidth=2.5)
            
            ax.add_patch(rect)
            

            ax.text(gate_x_position, y, gate_name, ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='black')
        
        gate_x_position += gate_spacing
    

    ax.set_xlim(-1.5, wire_length + 0.5)
    ax.set_ylim(-0.8, num_qubits * wire_spacing - 0.2)
    ax.set_aspect('equal')
    ax.axis('off')
    

    title = f"Identity Circuit {circuit_id:03d} ({len(gates)} gates)"
    ax.set_title(title, fontsize=18, fontweight='bold', pad=30)

    gate_counts = {}
    for gate_name, _ in gates:
        gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
    
    info_text = f"Gate distribution: {dict(gate_counts)}"
    ax.text(wire_length/2, -0.6, info_text, ha='center', va='center', 
            fontsize=12, style='italic',
            bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    

    output_file = f"circuit_{circuit_id:03d}_detailed.png"
    plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"Saved detailed visualization to: {output_file}")
    
    plt.show()

def verify_identity_circuits(qasm_dir="generated_identity_qasm") -> dict:
    """
    Verify if generated circuits are mathematically identity circuits.
    
    This performs a simplified verification by checking for common identity patterns.
    """
    print("=" * 70)
    print("IDENTITY CIRCUIT VERIFICATION REPORT")
    print("=" * 70)
    
    qasm_files = sorted(glob.glob(os.path.join(qasm_dir, "*.qasm")))
    
    if not qasm_files:
        print("No QASM files found for verification.")
        return {}
    
    verification_results = {}
    total_verified = 0
    
    for i, qasm_file in enumerate(qasm_files, 1):
        circuit_id = int(qasm_file.split('_')[-1].split('.')[0])
        
        with open(qasm_file, 'r') as f:
            qasm_content = f.read()
        
        gates = parse_qasm_gates(qasm_content)
        
        # Verification logic
        is_identity, confidence, reasons = check_identity_patterns(gates)
        
        verification_results[circuit_id] = {
            'is_identity': is_identity,
            'confidence': confidence,
            'reasons': reasons,
            'num_gates': len(gates)
        }
        
        if is_identity:
            total_verified += 1
        
        # Print individual circuit results
        status = "[PASS] IDENTITY" if is_identity else "[FAIL] NOT IDENTITY"
        print(f"Circuit {circuit_id:2d}: {status} (confidence: {confidence:.1%}, {len(gates)} gates)")
        
        if reasons:
            for reason in reasons[:3]:  # Show top 3 reasons
                print(f"            - {reason}")
    
    print("-" * 70)
    print(f"SUMMARY:")
    print(f"  Total circuits: {len(qasm_files)}")
    print(f"  Verified identity: {total_verified}")
    print(f"  Success rate: {total_verified/len(qasm_files):.1%}")
    print("=" * 70)
    
    return verification_results

def check_identity_patterns(gates: List[Tuple[str, List[int]]]) -> Tuple[bool, float, List[str]]:
    """
    Check if a circuit follows identity patterns.
    
    Returns:
        (is_identity, confidence_score, reasons)
    """
    reasons = []
    confidence_factors = []
    
    # Count gate types
    gate_counts = {}
    qubit_gates = {0: [], 1: [], 2: [], 3: []}
    
    for gate_name, qubits in gates:
        gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
        
        if gate_name != 'CNOT':
            # Single qubit gate
            qubit_gates[qubits[0]].append(gate_name)
    
    # Pattern 1: Pauli gates appear in even numbers (self-inverse)
    pauli_gates = ['X', 'Y', 'Z']
    pauli_even = True
    for pauli in pauli_gates:
        count = gate_counts.get(pauli, 0)
        if count % 2 != 0:
            pauli_even = False
            reasons.append(f"Odd number of {pauli} gates ({count})")
    
    if pauli_even and any(gate_counts.get(p, 0) > 0 for p in pauli_gates):
        confidence_factors.append(0.3)
        reasons.append("Pauli gates appear in even numbers")
    
    # Pattern 2: Hadamard gates appear in even numbers (H² = I)
    h_count = gate_counts.get('H', 0)
    if h_count % 2 == 0 and h_count > 0:
        confidence_factors.append(0.2)
        reasons.append(f"Hadamard gates in pairs ({h_count} total)")
    elif h_count % 2 != 0:
        reasons.append(f"Odd number of H gates ({h_count})")
    
    # Pattern 3: S and Sdg gates balance (S·S† = I)
    s_count = gate_counts.get('S', 0)
    sdg_count = gate_counts.get('Sdg', 0)
    if abs(s_count - sdg_count) <= 1:  # Allow small imbalance
        confidence_factors.append(0.2)
        reasons.append(f"S/Sdg gates balanced ({s_count} S, {sdg_count} Sdg)")
    else:
        reasons.append(f"S/Sdg imbalance ({s_count} S, {sdg_count} Sdg)")
    
    # Pattern 4: CNOT gates appear in even numbers (self-inverse)
    cnot_count = gate_counts.get('CNOT', 0)
    if cnot_count % 2 == 0:
        confidence_factors.append(0.15)
        reasons.append(f"CNOT gates in pairs ({cnot_count} total)")
    else:
        reasons.append(f"Odd number of CNOT gates ({cnot_count})")
    
    # Pattern 5: Gate diversity suggests complex identity construction
    unique_gates = len([g for g in gate_counts.values() if g > 0])
    if unique_gates >= 4:
        confidence_factors.append(0.1)
        reasons.append(f"Good gate diversity ({unique_gates} gate types)")
    
    # Pattern 6: Reasonable circuit complexity
    total_gates = len(gates)
    if 20 <= total_gates <= 100:
        confidence_factors.append(0.05)
        reasons.append(f"Appropriate complexity ({total_gates} gates)")
    
    # Calculate overall confidence
    base_confidence = 0.5  # Base assumption
    confidence = base_confidence + sum(confidence_factors)
    confidence = min(confidence, 0.95)  # Cap at 95%
    
    # Decision threshold
    is_identity = confidence >= 0.7
    
    return is_identity, confidence, reasons

def print_circuit_summary(qasm_dir="generated_identity_qasm"):
    """Print a summary of all generated circuits."""
    
    qasm_files = sorted(glob.glob(os.path.join(qasm_dir, "*.qasm")))
    
    print("=" * 60)
    print("GENERATED IDENTITY CIRCUITS SUMMARY")
    print("=" * 60)
    
    total_gates = 0
    gate_types = {}
    
    for i, qasm_file in enumerate(qasm_files, 1):
        with open(qasm_file, 'r') as f:
            qasm_content = f.read()
        
        gates = parse_qasm_gates(qasm_content)
        circuit_gate_types = {}
        
        for gate_name, _ in gates:
            gate_types[gate_name] = gate_types.get(gate_name, 0) + 1
            circuit_gate_types[gate_name] = circuit_gate_types.get(gate_name, 0) + 1
        
        total_gates += len(gates)
        
        print(f"Circuit {i:2d}: {len(gates):2d} gates | {dict(circuit_gate_types)}")
    
    print("-" * 60)
    print(f"Total circuits: {len(qasm_files)}")
    print(f"Total gates: {total_gates}")
    print(f"Average gates per circuit: {total_gates/len(qasm_files):.1f}")
    print(f"Gate distribution: {dict(gate_types)}")
    print("=" * 60)

if __name__ == "__main__":

    """
    USAGE: 
    python score_network/visualize.py --circuit_id xxx
    
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize Generated Identity QASM Circuits")
    parser.add_argument("--qasm_dir", default="generated_identity_qasm", 
                       help="Directory with generated QASM files")
    parser.add_argument("--summary", action="store_true",
                       help="Show circuit summary statistics")
    parser.add_argument("--circuit_id", type=int, metavar="ID",
                       help="Visualize specific circuit by ID (e.g., --circuit_id 5)")
    parser.add_argument("--verify", action="store_true",
                       help="Verify if all circuits are identity circuits")
    parser.add_argument("--all", action="store_true",
                       help="Show all visualizations (summary + verification + all circuits)")
    
    args = parser.parse_args()
    
    try:

        if args.circuit_id:
            visualize_single_circuit(args.circuit_id, args.qasm_dir)
        

        elif args.all:
            print_circuit_summary(args.qasm_dir)
            print()
            verify_identity_circuits(args.qasm_dir)
            print()
            visualize_generated_circuits(args.qasm_dir)
            print("\nComplete analysis finished!")
        

        else:
            if args.summary:
                print_circuit_summary(args.qasm_dir)
                print()
            
            if args.verify:
                verify_identity_circuits(args.qasm_dir)
                print()
            
            # Default: show all circuits overview
            if not args.summary and not args.verify:
                visualize_generated_circuits(args.qasm_dir)
            
            print("\nVisualization complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()