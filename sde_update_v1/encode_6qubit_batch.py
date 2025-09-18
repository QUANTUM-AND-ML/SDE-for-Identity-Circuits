#!/usr/bin/env python3
"""
Batch encode 6-qubit QASM circuits with error handling and progress tracking.
"""

import json
import os
from circuit_encoder import QuantumCircuitEncoder
from tqdm import tqdm
import traceback

def encode_6qubit_circuits_batch():
    """Encode 6-qubit circuits in batches to avoid memory issues."""
    
    encoder = QuantumCircuitEncoder(num_qubits=6)
    qasm_dir = "identity_qasm_6"
    output_file = "identity_circuits_6qubit_encoded.json"
    
    if not os.path.exists(qasm_dir):
        print(f"❌ Directory {qasm_dir} not found")
        return None
    
    # Get all QASM files
    qasm_files = []
    for filename in os.listdir(qasm_dir):
        if filename.endswith('.qasm'):
            qasm_files.append(os.path.join(qasm_dir, filename))
    
    qasm_files.sort()
    print(f"Found {len(qasm_files)} QASM files to process...")
    
    # Encode circuits in batches
    encoded_circuits = []
    max_gates = 0
    batch_size = 1000  # Process in smaller batches for 6-qubit circuits
    
    for i in tqdm(range(0, len(qasm_files), batch_size), desc="Processing batches"):
        batch_files = qasm_files[i:i+batch_size]
        
        for j, qasm_file in enumerate(batch_files):
            try:
                # Parse QASM file to circuit dictionary
                circuit_dict = encoder.parse_qasm_file(qasm_file)
                
                # Encode the circuit
                circuit_ops, gate_matrix, adj_matrix = encoder.encode_circuit(circuit_dict)
                
                max_gates = max(max_gates, len(circuit_dict['gates']))
                
                encoded_circuit = {
                    'circuit_index': i + j,
                    'source_file': circuit_dict['source_file'],
                    'num_qubits': circuit_dict['num_qubits'],
                    'num_gates': len(circuit_dict['gates']),
                    'op_list': circuit_ops,
                    'gate_matrix': gate_matrix,
                    'adj_matrix': adj_matrix.tolist()
                }
                
                encoded_circuits.append(encoded_circuit)
                
            except Exception as e:
                print(f"❌ Error processing {os.path.basename(qasm_file)}: {str(e)}")
                continue
        
        # Save progress every 5 batches
        if (i // batch_size + 1) % 5 == 0:
            print(f"Processed {i + len(batch_files)}/{len(qasm_files)} circuits...")
    
    print(f"Successfully encoded {len(encoded_circuits)} circuits")
    
    # Create metadata
    encoded_metadata = {
        'source_directory': qasm_dir,
        'encoded_at': '2025-09-16T15:00:00',
        'num_circuits': len(encoded_circuits),
        'num_qubits': 6,
        'max_gates': max_gates,
        'encoding_method': 'QASM to circuit_generator.py compatible',
        'encoding_features': {
            'adjacency_matrix_shape': "(num_ops, num_ops) - represents temporal dependencies",
            'adjacency_matrix_description': "Tracks execution order dependencies between operations on same qubits",
            'gate_matrix_shape': f"(num_ops, {encoder.max_gate_types + encoder.num_qubits})",
            'gate_matrix_features': [
                f'gate_type_one_hot ({encoder.max_gate_types} features)',
                f'qubit_involvement ({encoder.num_qubits} features: 0=not involved, -1=control, 1=target/single)'
            ]
        },
        'gate_encoding': {
            'START': 'Circuit start token',
            'END': 'Circuit end token',
            'gates_supported': encoder.allowed_gates
        },
        'qasm_gates_processed': {
            'single_qubit': ['h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg'],
            'two_qubit': ['cx', 'cz', 'cy'],
            'parametric': ['rx', 'ry', 'rz', 'cry']
        }
    }
    
    # Prepare output data
    output_data = {
        'metadata': encoded_metadata,
        'encoded_circuits': encoded_circuits
    }
    
    # Save to JSON with error handling
    try:
        print(f"Saving {len(encoded_circuits)} circuits to {output_file}...")
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"✅ Successfully saved to: {output_file}")
        print(f"Average gates per circuit: {max_gates/len(encoded_circuits) if encoded_circuits else 0:.1f}")
        return output_file
    except Exception as e:
        print(f"❌ Error saving to JSON: {str(e)}")
        traceback.print_exc()
        return None

if __name__ == "__main__":
    encode_6qubit_circuits_batch()
