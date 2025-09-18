"""
Circuit Encoder for Quantum Circuits

Converts quantum circuit architectures into adjacency matrices and gate matrices
for use in machine learning models. Each encoded circuit is stored as:
[op_list, gate_matrix, adj_matrix]


"""

import json
import os
import glob
import numpy as np
import re
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime


class QuantumCircuitEncoder:
    """
    Encodes quantum circuits into matrix representations.
    
    Adjacency Matrix: Represents qubit connections and gate interactions
    Operation Matrix: Represents gate types and parameters in a structured format
    """
    
    def __init__(self, num_qubits: int = 4):
        self.num_qubits = num_qubits
        
        # Define gate type mappings for both circuit_generator.py and QASM format
        self.allowed_gates = ['PauliX', 'PauliY', 'PauliZ', 'Hadamard', 'RX', 'RY', 'RZ', 'CNOT', 'CZ', 'U3', 'SWAP', 'S', 'Sdg']
        

        ops = self.allowed_gates.copy()
        ops.insert(0, 'START')
        ops.append('END')
        
        self.gate_dict = {}
        ops_len = len(ops)
        for i in range(ops_len):
            # Create one-hot encoding vector
            one_hot = [0] * ops_len
            one_hot[i] = 1
            self.gate_dict[ops[i]] = one_hot
        
        self.max_gate_types = ops_len
    
    def create_adjacency_matrix(self, circuit_ops: List) -> np.ndarray:
        """
        Create adjacency matrix representing temporal dependencies between operations.
        Based on circuit_generator.py implementation to properly track execution order.
        
        Args:
            circuit_ops: List of circuit operations including START and END tokens
            
        Returns:
            Adjacency matrix (num_ops x num_ops) representing operation dependencies
        """
        num_ops = len(circuit_ops)
        adj_matrix = np.zeros((num_ops, num_ops), dtype=int)
        
        # Track the last operation on each qubit
        qubit_last_op = {q: 0 for q in range(self.num_qubits)}
        
        # Process operations to build temporal dependencies
        for current_idx in range(1, num_ops - 1):  # Skip START (0) and END (last)
            current_op = circuit_ops[current_idx]
            
            # Get qubits affected by current operation
            if isinstance(current_op, tuple):
                if current_op[0] in ['CNOT', 'CZ', 'SWAP']:
                    wires = [current_op[1], current_op[2]]
                else:
                    wires = [current_op[1]]
            else:
                # Single operation affecting all qubits
                wires = list(range(self.num_qubits))

            # Connect to previous operation on same qubits
            for q in wires:
                adj_matrix[qubit_last_op[q]][current_idx] = 1

            # Update last operation for affected qubits
            if isinstance(current_op, tuple) and current_op[0] in ['CNOT', 'CZ', 'SWAP']:
                for q in wires:
                    qubit_last_op[q] = current_idx
            else:
                if len(wires) == 1:
                    qubit_last_op[wires[0]] = current_idx

        # Connect all final operations to END
        end_idx = num_ops - 1
        for q in range(self.num_qubits):
            adj_matrix[qubit_last_op[q]][end_idx] = 1

        return adj_matrix
    
    def create_operation_matrix(self, circuit_ops: List) -> List[List]:
        """
        Create gate matrix representing operation types and qubit involvement.
        
        Args:
            circuit_ops: List of circuit operations including START and END tokens
            
        Returns:
            Gate matrix where each row represents an operation with:
            [gate_type_one_hot (15 features) + qubit_involvement (num_qubits features)]
        """
        gate_matrix = []
        
        for op in circuit_ops:
            if op == 'START':
                op_vector = self.gate_dict['START'] + [1] * self.num_qubits
            elif op == 'END':
                op_vector = self.gate_dict['END'] + [1] * self.num_qubits
            else:
                gate_name = op[0]
                if gate_name in ['CNOT', 'CZ']:
                    # Multi-qubit controlled gate
                    control_qubit = op[1]
                    target_qubit = op[2]
                    op_vector = self.gate_dict[gate_name].copy()
                    # Add qubit involvement: -1 for control, 1 for target, 0 for others
                    op_vector += [-1 if i == control_qubit else (1 if i == target_qubit else 0)
                                  for i in range(self.num_qubits)]
                elif gate_name == 'SWAP':
                    # Swap gate
                    qubit1, qubit2 = op[1], op[2]
                    op_vector = self.gate_dict[gate_name].copy()
                    # Both qubits involved equally
                    op_vector += [1 if i in [qubit1, qubit2] else 0
                                  for i in range(self.num_qubits)]
                elif gate_name in ['S', 'Sdg']:
                    # S and S-dagger gates
                    wires = [op[1]]
                    op_vector = self.gate_dict[gate_name].copy()
                    op_vector += [1 if i in wires else 0 for i in range(self.num_qubits)]
                else:
                    # Single-qubit gate
                    wires = [op[1]]
                    op_vector = self.gate_dict[gate_name].copy()
                    op_vector += [1 if i in wires else 0 for i in range(self.num_qubits)]
            
            gate_matrix.append(op_vector)
        
        return gate_matrix
    
    def convert_to_circuit_generator_format(self, circuit: Dict[str, Any]) -> List:
        """
        Convert circuit dictionary format to circuit_generator.py format.
        
        Args:
            circuit: Circuit dictionary with 'gates' and 'num_qubits'
            
        Returns:
            List of operations in circuit_generator.py format
        """
        circuit_list = []
        
        for gate in circuit['gates']:
            gate_name = gate['name']
            qubits = gate['qubits']
            params = gate.get('params', [])
            
            # Map gate names to circuit_generator format
            if gate_name in ['X', 'PauliX']:
                circuit_list.append(('PauliX', qubits[0]))
            elif gate_name in ['Y', 'PauliY']:
                circuit_list.append(('PauliY', qubits[0]))
            elif gate_name in ['Z', 'PauliZ']:
                circuit_list.append(('PauliZ', qubits[0]))
            elif gate_name in ['H', 'Hadamard']:
                circuit_list.append(('Hadamard', qubits[0]))
            elif gate_name == 'S':
                circuit_list.append(('S', qubits[0]))
            elif gate_name == 'Sdg':
                circuit_list.append(('Sdg', qubits[0]))
            elif gate_name == 'RX':
                circuit_list.append(('RX', qubits[0], params[0] if params else 0.0))
            elif gate_name == 'RY':
                circuit_list.append(('RY', qubits[0], params[0] if params else 0.0))
            elif gate_name == 'RZ':
                circuit_list.append(('RZ', qubits[0], params[0] if params else 0.0))
            elif gate_name == 'CNOT':
                circuit_list.append(('CNOT', qubits[0], qubits[1]))
            elif gate_name == 'CZ':
                circuit_list.append(('CZ', qubits[0], qubits[1]))
            elif gate_name == 'SWAP':
                circuit_list.append(('SWAP', qubits[0], qubits[1]))
            elif gate_name == 'U3':
                theta = params[0] if len(params) > 0 else 0.0
                phi = params[1] if len(params) > 1 else 0.0
                delta = params[2] if len(params) > 2 else 0.0
                circuit_list.append(('U3', qubits[0], theta, phi, delta))
        
        return circuit_list
    
    def parse_qasm_file(self, qasm_filepath: str) -> Dict[str, Any]:
        """
        
        Args:
            qasm_filepath: Path to QASM file
            
        Returns:
            Circuit dictionary with 'gates' and 'num_qubits'
        """
        with open(qasm_filepath, 'r') as f:
            qasm_content = f.read()
        
        # Parse QASM content
        gates = []
        num_qubits = 4  # Default for our identity circuits
        
        lines = qasm_content.strip().split('\n')
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('//') or line.startswith('OPENQASM') or line.startswith('include'):
                continue
            
            # Parse qubit register declaration
            if line.startswith('qreg'):
                match = re.match(r'qreg\s+(\w+)\[(\d+)\];', line)
                if match:
                    num_qubits = int(match.group(2))
                continue
            
            # Parse gate operations
            gate_info = self._parse_qasm_gate(line)
            if gate_info:
                gates.append(gate_info)
        
        return {
            'gates': gates,
            'num_qubits': num_qubits,
            'source_file': os.path.basename(qasm_filepath)
        }
    
    def _parse_qasm_gate(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Parse a single QASM gate line.
        
        Args:
            line: QASM gate line
            
        Returns:
            Gate dictionary or None if not a valid gate
        """
        line = line.rstrip(';')
        
        # Single qubit gates
        if line.startswith('h '):
            match = re.match(r'h\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'Hadamard', 'qubits': [int(match.group(1))], 'params': []}
        
        elif line.startswith('x '):
            match = re.match(r'x\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'PauliX', 'qubits': [int(match.group(1))], 'params': []}
        
        elif line.startswith('y '):
            match = re.match(r'y\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'PauliY', 'qubits': [int(match.group(1))], 'params': []}
        
        elif line.startswith('z '):
            match = re.match(r'z\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'PauliZ', 'qubits': [int(match.group(1))], 'params': []}
        
        elif line.startswith('s '):
            match = re.match(r's\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'S', 'qubits': [int(match.group(1))], 'params': []}
        
        elif line.startswith('sdg '):
            match = re.match(r'sdg\s+q\[(\d+)\]', line)
            if match:
                return {'name': 'Sdg', 'qubits': [int(match.group(1))], 'params': []}
        
        # Two qubit gates
        elif line.startswith('cx '):
            match = re.match(r'cx\s+q\[(\d+)\],q\[(\d+)\]', line)
            if match:
                control = int(match.group(1))
                target = int(match.group(2))
                return {'name': 'CNOT', 'qubits': [control, target], 'params': []}
        
        # Rotation gates with parameters
        elif line.startswith('rx('):
            match = re.match(r'rx\(([^)]+)\)\s+q\[(\d+)\]', line)
            if match:
                angle = float(match.group(1))
                qubit = int(match.group(2))
                return {'name': 'RX', 'qubits': [qubit], 'params': [angle]}
        
        elif line.startswith('ry('):
            match = re.match(r'ry\(([^)]+)\)\s+q\[(\d+)\]', line)
            if match:
                angle = float(match.group(1))
                qubit = int(match.group(2))
                return {'name': 'RY', 'qubits': [qubit], 'params': [angle]}
        
        elif line.startswith('rz('):
            match = re.match(r'rz\(([^)]+)\)\s+q\[(\d+)\]', line)
            if match:
                angle = float(match.group(1))
                qubit = int(match.group(2))
                return {'name': 'RZ', 'qubits': [qubit], 'params': [angle]}
        
        return None
    
    def encode_circuit(self, circuit: Dict[str, Any]) -> Tuple[List, List[List], np.ndarray]:
        """
        
        Args:
            circuit: Circuit dictionary
            
        Returns:
            Tuple of (circuit_operations_list, gate_matrix, adjacency_matrix)
        """
        # Update num_qubits from circuit if provided
        if 'num_qubits' in circuit:
            self.num_qubits = circuit['num_qubits']
            
        # Convert to circuit_generator format
        circuit_list = self.convert_to_circuit_generator_format(circuit)
        
        # Create circuit_ops with START and END tokens (like circuit_generator.py)
        circuit_ops = ['START'] + circuit_list + ['END']
        
        # Generate matrices using circuit_generator.py approach
        gate_matrix = self.create_operation_matrix(circuit_ops)
        adj_matrix = self.create_adjacency_matrix(circuit_ops)
        
        return circuit_ops, gate_matrix, adj_matrix
    
    def encode_circuits_from_json(self, json_filepath: str, output_dir: Optional[str] = None) -> str:
        """
        Encode all circuits from a JSON file and save encoded versions.
        
        Args:
            json_filepath: Path to input JSON file with circuits
            output_dir: Directory to save encoded circuits (default: same as input)
            
        Returns:
            Path to the output JSON file with encoded circuits
        """
        # Load circuits
        with open(json_filepath, 'r') as f:
            data = json.load(f)
        
        circuits = data['circuits']
        metadata = data['metadata']
        
        # Determine max gates for consistent operation matrix size
        max_gates = max(len(circuit['gates']) for circuit in circuits)
        
        # Encode all circuits
        encoded_circuits = []
        for i, circuit in enumerate(circuits):
            try:
                circuit_ops, gate_matrix, adj_matrix = self.encode_circuit(circuit)
                
                encoded_circuit = {
                    'circuit_index': i,
                    'num_qubits': circuit['num_qubits'],
                    'num_gates': len(circuit['gates']),
                    'op_list': circuit_ops,
                    'gate_matrix': gate_matrix,
                    'adj_matrix': adj_matrix.tolist()
                }
                
                encoded_circuits.append(encoded_circuit)
                
            except Exception as e:
                print(f"Error encoding circuit {i}: {str(e)}")
                continue
        
        # Create output metadata
        encoded_metadata = {
            'original_file': os.path.basename(json_filepath),
            'encoded_at': datetime.now().isoformat(),
            'num_circuits': len(encoded_circuits),
            'max_qubits': metadata.get('max_qubits', 0),
            'max_gates': max_gates,
            'encoding_method': 'circuit_generator.py compatible',
            'encoding_features': {
                'adjacency_matrix_shape': f"(num_ops, num_ops) - represents temporal dependencies",
                'adjacency_matrix_description': "Tracks execution order dependencies between operations on same qubits",
                'gate_matrix_shape': f"(num_ops, {self.max_gate_types + self.num_qubits})",
                'gate_matrix_features': [
                    f'gate_type_one_hot ({self.max_gate_types} features)',
                    f'qubit_involvement ({self.num_qubits} features: 0=not involved, -1=control, 1=target/single)'
                ]
            },
            'gate_encoding': {
                'START': 'Circuit start token',
                'END': 'Circuit end token',
                'gates': self.allowed_gates
            },
            'qubit_encoding': {
                'single_qubit_gates': '1 = qubit involved',
                'controlled_gates': '-1 = control qubit, 1 = target qubit',
                'swap_gates': '1 = both qubits involved equally'
            }
        }
        
        # Prepare output
        output_data = {
            'metadata': encoded_metadata,
            'encoded_circuits': encoded_circuits
        }
        
        # Determine output path
        if output_dir is None:
            output_dir = os.path.dirname(json_filepath)
        
        input_name = os.path.splitext(os.path.basename(json_filepath))[0]
        output_path = os.path.join(output_dir, f"{input_name}_encoded.json")
        
        # Save encoded circuits
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Encoded {len(encoded_circuits)} circuits saved to: {output_path}")
        return output_path
    
    def batch_encode_circuits(self, input_dir: str, output_dir: Optional[str] = None) -> List[str]:
        """
        Encode all circuit JSON files in a directory.
        
        Args:
            input_dir: Directory containing circuit JSON files
            output_dir: Directory to save encoded files (default: same as input)
            
        Returns:
            List of output file paths
        """
        if output_dir is None:
            output_dir = input_dir
        
        # Find all circuit JSON files
        json_pattern = os.path.join(input_dir, "circuits_*.json")
        json_files = glob.glob(json_pattern)
        
        if not json_files:
            print(f"No circuit files found in {input_dir}")
            return []
        
        output_files = []
        for json_file in sorted(json_files):
            try:
                output_file = self.encode_circuits_from_json(json_file, output_dir)
                output_files.append(output_file)
            except Exception as e:
                print(f"Error processing {json_file}: {str(e)}")
        
        print(f"\nBatch encoding complete. Processed {len(output_files)} files.")
        return output_files
    
    def load_encoded_circuits(self, encoded_json_path: str) -> Tuple[Dict, List[Tuple]]:
        """
        Load encoded circuits from JSON file.
        
        Args:
            encoded_json_path: Path to encoded circuits JSON file
            
        Returns:
            Tuple of (metadata, list of (op_list, gate_matrix, adj_matrix))
        """
        with open(encoded_json_path, 'r') as f:
            data = json.load(f)
        
        metadata = data['metadata']
        encoded_circuits = data['encoded_circuits']
        
        circuits = []
        for circuit_data in encoded_circuits:
            op_list = circuit_data['op_list']
            gate_matrix = circuit_data['gate_matrix']
            adj_matrix = np.array(circuit_data['adj_matrix'])
            circuits.append((op_list, gate_matrix, adj_matrix))
        
        return metadata, circuits

    def encode_qasm_circuits(self, qasm_dir: str = "identity_qasm", output_file: str = "identity_circuits_encoded.json") -> str:
        """
        Process all QASM files from identity_qasm folder and convert to encoded format.
        
        Args:
            qasm_dir: Directory containing QASM files
            output_file: Output JSON filename
            
        Returns:
            Path to the output JSON file
        """
        if not os.path.exists(qasm_dir):
            raise FileNotFoundError(f"Directory {qasm_dir} not found")
        
        # Find all QASM files
        qasm_pattern = os.path.join(qasm_dir, "*.qasm")
        qasm_files = glob.glob(qasm_pattern)
        
        if not qasm_files:
            raise FileNotFoundError(f"No QASM files found in {qasm_dir}")
        
        print(f"Found {len(qasm_files)} QASM files to process...")
        
        # Encode all circuits
        encoded_circuits = []
        max_gates = 0
        
        for i, qasm_file in enumerate(sorted(qasm_files)):
            try:
                # Parse QASM file to circuit dictionary
                circuit_dict = self.parse_qasm_file(qasm_file)
                
                # Encode the circuit
                circuit_ops, gate_matrix, adj_matrix = self.encode_circuit(circuit_dict)
                
                max_gates = max(max_gates, len(circuit_dict['gates']))
                
                encoded_circuit = {
                    'circuit_index': i,
                    'source_file': circuit_dict['source_file'],
                    'num_qubits': circuit_dict['num_qubits'],
                    'num_gates': len(circuit_dict['gates']),
                    'op_list': circuit_ops,
                    'gate_matrix': gate_matrix,
                    'adj_matrix': adj_matrix.tolist()
                }
                
                encoded_circuits.append(encoded_circuit)
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(qasm_files)} circuits...")
                    
            except Exception as e:
                print(f"Error processing {os.path.basename(qasm_file)}: {str(e)}")
                continue
        
        # Create metadata
        encoded_metadata = {
            'source_directory': qasm_dir,
            'encoded_at': datetime.now().isoformat(),
            'num_circuits': len(encoded_circuits),
            'num_qubits': 4,
            'max_gates': max_gates,
            'encoding_method': 'QASM to circuit_generator.py compatible',
            'encoding_features': {
                'adjacency_matrix_shape': "(num_ops, num_ops) - represents temporal dependencies",
                'adjacency_matrix_description': "Tracks execution order dependencies between operations on same qubits",
                'gate_matrix_shape': f"(num_ops, {self.max_gate_types + self.num_qubits})",
                'gate_matrix_features': [
                    f'gate_type_one_hot ({self.max_gate_types} features)',
                    f'qubit_involvement ({self.num_qubits} features: 0=not involved, -1=control, 1=target/single)'
                ]
            },
            'gate_encoding': {
                'START': 'Circuit start token',
                'END': 'Circuit end token',
                'gates_supported': self.allowed_gates
            },
            'qasm_gates_processed': {
                'single_qubit': ['h', 'x', 'y', 'z', 's', 'sdg'],
                'two_qubit': ['cx'],
                'parametric': ['rx', 'ry', 'rz']
            }
        }
        
        # Prepare output data
        output_data = {
            'metadata': encoded_metadata,
            'encoded_circuits': encoded_circuits
        }
        
        # Save to JSON
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nSuccessfully encoded {len(encoded_circuits)} circuits")
        print(f"Saved to: {output_file}")
        print(f"Average gates per circuit: {max_gates/len(encoded_circuits) if encoded_circuits else 0:.1f}")
        
        return output_file


def find_circuit_files(directory: str = None) -> List[str]:
    """
    Find all circuit JSON files in the specified directory.
    
    Args:
        directory: Directory to search (default: generated_circuit folder)
        
    Returns:
        List of JSON file paths
    """
    if directory is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        directory = os.path.join(script_dir, "generated_circuit")
    
    if not os.path.exists(directory):
        return []
    
    json_files = glob.glob(os.path.join(directory, "circuits_*.json"))
    return sorted(json_files)


def interactive_encoder():
    """
    Interactive function to encode circuits.
    """
    print("Quantum Circuit Encoder")
    print("=" * 30)
    print()
    
    # Find available circuit files
    circuit_files = find_circuit_files()
    
    if not circuit_files:
        print("No circuit files found in generated_circuit folder.")
        return
    
    print("Available circuit files:")
    for i, filepath in enumerate(circuit_files):
        filename = os.path.basename(filepath)
        print(f"{i}: {filename}")
    
    print()
    
    try:
        # Get user choice
        choice = input("Enter file number to encode (or 'all' for batch processing): ")
        
        encoder = QuantumCircuitEncoder(num_qubits=4)  # Default to 4, will be updated from circuit data
        
        if choice.lower() == 'all':
            # Batch encode all files
            script_dir = os.path.dirname(os.path.abspath(__file__))
            circuit_dir = os.path.join(script_dir, "generated_circuit")
            encoded_dir = os.path.join(script_dir, "encoded_circuits")
            
            # Create output directory if it doesn't exist
            os.makedirs(encoded_dir, exist_ok=True)
            
            output_files = encoder.batch_encode_circuits(circuit_dir, encoded_dir)
            print(f"\nEncoded {len(output_files)} files to {encoded_dir}")
            
        else:
            # Encode single file
            file_idx = int(choice)
            if 0 <= file_idx < len(circuit_files):
                filepath = circuit_files[file_idx]
                
                # Create encoded_circuits directory
                script_dir = os.path.dirname(os.path.abspath(__file__))
                encoded_dir = os.path.join(script_dir, "encoded_circuits")
                os.makedirs(encoded_dir, exist_ok=True)
                
                output_file = encoder.encode_circuits_from_json(filepath, encoded_dir)
                print(f"\nEncoded file saved to: {output_file}")
            else:
                print("Invalid file number.")
                
    except ValueError:
        print("Please enter a valid number or 'all'.")
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"Error: {e}")


# Main execution
if __name__ == "__main__":
    print("Quantum Circuit Encoder")
    print("=" * 30)
    print()
    print("Choose an option:")
    print("1. Process QASM files from identity_qasm folder")
    print("2. Interactive encoder for JSON circuits")
    print()
    
    try:
        choice = input("Enter your choice (1 or 2): ").strip()
        
        if choice == "1":
            # Process QASM files
            encoder = QuantumCircuitEncoder(num_qubits=4)
            output_file = encoder.encode_qasm_circuits()
            print(f"\nQASM circuits encoded successfully!")
            print(f"Output saved to: {output_file}")
            
        elif choice == "2":
            # Run interactive encoder
            interactive_encoder()
            
        else:
            print("Invalid choice. Please enter 1 or 2.")
            
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"Error: {e}")