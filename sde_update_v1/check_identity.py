import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def is_identity_circuit(qasm_string):
    """
    Check if a QASM circuit implements the identity operation.
    
    Args:
        qasm_string (str): QASM code as a string
        
    Returns:
        bool: True if the circuit is identity, False otherwise
    """
    try:
        # QASM string into QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_string)
        
        # Get the unitary matrix of the circuit
        unitary = Operator(circuit).data
        
        # Create identity matrix of the same size
        n_qubits = circuit.num_qubits
        identity = np.eye(2**n_qubits, dtype=complex)
        
        # Check if circuit unitary is close to identity (within numerical precision)
        return np.allclose(unitary, identity, atol=1e-10)
        
    except Exception as e:
        print(f"Error processing circuit: {e}")
        return False


def check_identity_from_file(file_path):
    """
    Check if a QASM circuit from file is identity.
    
    Args:
        file_path (str): Path to QASM file
        
    Returns:
        bool: True if the circuit is identity, False otherwise
    """
    try:
        with open(file_path, 'r') as f:
            qasm_string = f.read()
        return is_identity_circuit(qasm_string)
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return False


def check_multiple_circuits(qasm_list):
    """
    Check multiple QASM circuits for identity.
    
    Args:
        qasm_list (list): List of QASM strings or file paths
        
    Returns:
        list: List of boolean results for each circuit
    """
    results = []
    for i, qasm in enumerate(qasm_list):
        if qasm.endswith('.qasm') or '/' in qasm or '\\' in qasm:
            # Treat as file path
            result = check_identity_from_file(qasm)
        else:
            # Treat as QASM string
            result = is_identity_circuit(qasm)
        
        results.append(result)
        print(f"Circuit {i+1}: {'Identity' if result else 'Not Identity'}")
    
    return results


if __name__ == "__main__":
    import os
    import glob
    
    # Path to the generated QASM circuits
    qasm_folder = "score_network/generated_identity_qasm"
    
    print("Checking generated QASM circuits for identity property...")
    print("=" * 60)

    # find all the file related to the qasm
    qasm_files = glob.glob(os.path.join(qasm_folder, "*.qasm"))
    
    if not qasm_files:
        print(f"No QASM files found in {qasm_folder}")
    else:
        identity_count = 0
        total_count = len(qasm_files)
        
        for qasm_file in sorted(qasm_files):
            filename = os.path.basename(qasm_file)
            result = check_identity_from_file(qasm_file)
            
            if result:
                identity_count += 1
                status = "[IDENTITY]"
            else:
                status = "[NOT IDENTITY]"
            
            print(f"{filename}: {status}")
        
        print("=" * 60)
        print(f"Summary: {identity_count}/{total_count} circuits are identity")
        print(f"Identity rate: {identity_count/total_count*100:.1f}%")