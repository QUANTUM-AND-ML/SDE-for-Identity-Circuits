#!/usr/bin/env python3
"""
Verify and Filter Generated PQC Circuits

This script verifies whether generated quantum circuits are identity circuits (identity matrices),
and saves correctly verified PQC circuits to the filtered_identity_results/ folder.
"""

import os
import json
import shutil
import glob
from datetime import datetime
from typing import List, Dict, Tuple
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from tqdm import tqdm


def is_identity_circuit(qasm_string: str) -> bool:
    """
    Check if a QASM circuit implements identity operation
    
    Args:
        qasm_string (str): QASM code string
        
    Returns:
        bool: True if the circuit is an identity circuit, False otherwise
    """
    try:
        # Convert QASM string to QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_string)
        
        # Get circuit unitary matrix
        unitary = Operator(circuit).data
        
        # Create identity matrix of the same size
        n_qubits = circuit.num_qubits
        identity = np.eye(2**n_qubits, dtype=complex)
        
        # Check if circuit unitary is close to identity matrix (within numerical precision)
        return np.allclose(unitary, identity, atol=1e-10)
        
    except Exception as e:
        print(f"Error processing circuit: {e}")
        return False


def verify_qasm_file(file_path: str) -> bool:
    """
    Verify if a QASM circuit file is an identity circuit
    
    Args:
        file_path (str): QASM file path
        
    Returns:
        bool: True if the circuit is an identity circuit, False otherwise
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            qasm_string = f.read()
        return is_identity_circuit(qasm_string)
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return False


def verify_and_filter_circuits(input_dir: str, output_base_dir: str) -> Dict:
    """
    Verify and filter generated quantum circuits
    
    Args:
        input_dir (str): Input directory (containing generated QASM files)
        output_base_dir (str): Output base directory (filtered_identity_results/)
        
    Returns:
        Dict: Verification result statistics
    """
    print(f"Starting circuit verification, input directory: {input_dir}")
    print(f"Output directory: {output_base_dir}")
    
    # Create output directory structure
    successful_dir = os.path.join(output_base_dir, "successful_identity_circuits")
    failed_dir = os.path.join(output_base_dir, "failed_circuits")
    reports_dir = os.path.join(output_base_dir, "reports")
    
    for dir_path in [successful_dir, failed_dir, reports_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Find all QASM files
    qasm_pattern = os.path.join(input_dir, "*.qasm")
    qasm_files = glob.glob(qasm_pattern)
    
    if not qasm_files:
        print(f"No QASM files found in {input_dir}")
        return {"error": "No QASM files found"}
    
    print(f"Found {len(qasm_files)} QASM files")
    
    # Verification result statistics
    successful_count = 0
    failed_count = 0
    successful_files = []
    failed_files = []
    
    # Verify each circuit
    print("Starting circuit verification...")
    for qasm_file in tqdm(qasm_files, desc="Verification progress"):
        filename = os.path.basename(qasm_file)
        is_identity = verify_qasm_file(qasm_file)
        
        if is_identity:
            # Copy successful circuits to success directory
            dest_path = os.path.join(successful_dir, filename)
            shutil.copy2(qasm_file, dest_path)
            successful_files.append(filename)
            successful_count += 1
        else:
            # Copy failed circuits to failure directory
            dest_path = os.path.join(failed_dir, filename)
            shutil.copy2(qasm_file, dest_path)
            failed_files.append(filename)
            failed_count += 1
    
    # Calculate statistics
    total_count = len(qasm_files)
    success_rate = (successful_count / total_count) * 100 if total_count > 0 else 0
    
    # Generate verification report
    verification_report = {
        "verification_timestamp": datetime.now().isoformat(),
        "input_directory": input_dir,
        "output_directory": output_base_dir,
        "total_circuits": total_count,
        "successful_circuits": successful_count,
        "failed_circuits": failed_count,
        "success_rate_percent": round(success_rate, 2),
        "successful_files": successful_files,
        "failed_files": failed_files[:100],  # Only save first 100 failed filenames (avoid oversized reports)
        "statistics": {
            "expected_success_rate": 7.0,  # Expected success rate mentioned by user
            "actual_success_rate": round(success_rate, 2),
            "performance_vs_expected": "Above expected" if success_rate > 7.0 else "Meets expectation" if abs(success_rate - 7.0) < 1.0 else "Below expected"
        }
    }
    
    # Save JSON report
    json_report_path = os.path.join(reports_dir, "pqc_verification_report.json")
    with open(json_report_path, 'w', encoding='utf-8') as f:
        json.dump(verification_report, f, indent=2, ensure_ascii=False)
    
    # Generate Markdown report
    md_report_path = os.path.join(reports_dir, "pqc_verification_report.md")
    generate_markdown_report(verification_report, md_report_path)
    
    # Print result summary
    print(f"\n{'='*60}")
    print(f"Verification completed!")
    print(f"Total circuits: {total_count}")
    print(f"Successful (identity circuits): {successful_count} ({success_rate:.1f}%)")
    print(f"Failed (non-identity circuits): {failed_count} ({100-success_rate:.1f}%)")
    print(f"Successful circuits saved to: {successful_dir}")
    print(f"Failed circuits saved to: {failed_dir}")
    print(f"Verification report saved to: {reports_dir}")
    print(f"{'='*60}")
    
    return verification_report


def generate_markdown_report(report_data: Dict, output_path: str):
    """Generate Markdown format verification report"""
    
    md_content = f"""# PQC Identity Circuit Verification Report

## Verification Overview

- **Verification Time**: {report_data['verification_timestamp']}
- **Input Directory**: `{report_data['input_directory']}`
- **Output Directory**: `{report_data['output_directory']}`

## Verification Result Statistics

| Metric | Count | Percentage |
|--------|-------|-----------|
| Total Circuits | {report_data['total_circuits']} | 100.0% |
| **Successful (Identity Circuits)** | **{report_data['successful_circuits']}** | **{report_data['success_rate_percent']:.1f}%** |
| Failed (Non-Identity Circuits) | {report_data['failed_circuits']} | {100-report_data['success_rate_percent']:.1f}% |

## Performance Analysis

- **Expected Success Rate**: {report_data['statistics']['expected_success_rate']:.1f}%
- **Actual Success Rate**: {report_data['statistics']['actual_success_rate']:.1f}%
- **Performance Assessment**: {report_data['statistics']['performance_vs_expected']}

## File Distribution

### Successful Identity Circuits ({report_data['successful_circuits']} files)
Files successfully verified as identity circuits have been saved to the `successful_identity_circuits/` directory.

### Failed Circuits ({report_data['failed_circuits']} files)
Circuits that failed identity verification have been saved to the `failed_circuits/` directory.

## Verification Method

This verification uses the Qiskit library:
1. Parse QASM strings into quantum circuits
2. Calculate the unitary matrix representation of circuits
3. Compare with identity matrices of corresponding dimensions
4. Use numerical precision threshold `atol=1e-10` for comparison

## Conclusion

{'✅ Verification completed successfully' if report_data['successful_circuits'] > 0 else '❌ No valid identity circuits found'}

A total of **{report_data['successful_circuits']} valid identity PQC circuits** were obtained, with a success rate of **{report_data['success_rate_percent']:.1f}%**.
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(md_content)


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Verify and filter generated PQC circuits")
    parser.add_argument("--input_dir", type=str, 
                       default="score_network/generated_identity_6000",
                       help="Input directory (containing generated QASM files)")
    parser.add_argument("--output_dir", type=str, 
                       default="filtered_identity_results",
                       help="Output directory (filtered_identity_results/)")
    
    args = parser.parse_args()
    
    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory {args.input_dir} does not exist")
        print("Please wait for inference code to complete circuit generation, or check if the path is correct")
        return
    
    # Run verification and filtering
    try:
        result = verify_and_filter_circuits(args.input_dir, args.output_dir)
        
        if "error" not in result:
            print(f"\n🎉 Verification completed! Obtained {result['successful_circuits']} valid identity PQC circuits")
        else:
            print(f"❌ Error in verification process: {result['error']}")
            
    except Exception as e:
        print(f"❌ Exception occurred during verification process: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
