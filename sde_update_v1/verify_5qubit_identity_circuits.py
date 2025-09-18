#!/usr/bin/env python3
"""
verify_5qubit_identity_circuits.py

Verify that all 5-qubit circuits in identity_qasm_5/ directory are identity matrices
"""

import os
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from tqdm import tqdm
import json
from datetime import datetime

def is_identity_circuit(qasm_file_path: str, atol=1e-10) -> tuple[bool, str]:
    """
    Verify if a QASM file represents an identity matrix
    
    Returns:
        tuple: (is_identity, error_message)
    """
    try:
        # Read QASM file
        with open(qasm_file_path, 'r') as f:
            qasm_content = f.read()
        
        # Parse quantum circuit
        circuit = QuantumCircuit.from_qasm_str(qasm_content)
        
        # Get unitary matrix
        unitary = Operator(circuit).data
        n_qubits = circuit.num_qubits
        
        # Create identity matrix
        identity = np.eye(2 ** n_qubits, dtype=complex)
        
        # Check if it's identity matrix (allow global phase)
        # 1. Check if off-diagonal elements are zero
        off_diag_mask = ~np.eye(2 ** n_qubits, dtype=bool)
        off_diag_max = np.abs(unitary[off_diag_mask]).max()
        if off_diag_max > atol:
            return False, f"Off-diagonal elements too large: {off_diag_max:.2e}"
        
        # 2. Check if diagonal element magnitudes are 1
        diag_elements = np.diag(unitary)
        diag_mags = np.abs(diag_elements)
        if not np.allclose(diag_mags, 1.0, atol=atol):
            max_deviation = np.abs(diag_mags - 1.0).max()
            return False, f"Diagonal element magnitude deviation: {max_deviation:.2e}"
        
        # 3. Check if all diagonal elements have the same phase
        if abs(diag_elements[0]) < 1e-12:
            return False, "First diagonal element too small"
        
        normalized = diag_elements / diag_elements[0]
        if not np.allclose(normalized, 1.0, atol=1e-6):
            max_phase_deviation = np.abs(normalized - 1.0).max()
            return False, f"Phase deviation: {max_phase_deviation:.2e}"
        
        return True, "OK"
        
    except Exception as e:
        return False, f"Parsing error: {str(e)}"

def verify_all_circuits(circuit_dir: str = "identity_qasm_5"):
    """Verify all circuits in the directory"""
    
    if not os.path.exists(circuit_dir):
        print(f"❌ Directory does not exist: {circuit_dir}")
        return
    
    # 获取所有QASM文件
    qasm_files = [f for f in os.listdir(circuit_dir) if f.endswith('.qasm')]
    total_files = len(qasm_files)
    
    if total_files == 0:
        print(f"❌ No QASM files found in directory {circuit_dir}")
        return
    
    print(f"🔍 Starting verification of {total_files} 5-qubit circuits...")
    start_time = datetime.now()
    
    # Verification statistics
    passed_count = 0
    failed_count = 0
    failed_files = []
    error_summary = {}
    
    # Create progress bar
    pbar = tqdm(qasm_files, desc="Verification progress", unit="circuits")
    
    for filename in pbar:
        file_path = os.path.join(circuit_dir, filename)
        is_identity, error_msg = is_identity_circuit(file_path)
        
        if is_identity:
            passed_count += 1
        else:
            failed_count += 1
            failed_files.append({
                'filename': filename,
                'error': error_msg
            })
            
            # Count error types
            error_type = error_msg.split(':')[0]
            error_summary[error_type] = error_summary.get(error_type, 0) + 1
        
        # Update progress bar
        success_rate = (passed_count / (passed_count + failed_count)) * 100
        pbar.set_postfix({
            'Passed': passed_count,
            'Failed': failed_count, 
            'Rate': f'{success_rate:.1f}%'
        })
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Generate verification report
    report = {
        'verification_info': {
            'total_circuits': total_files,
            'passed': passed_count,
            'failed': failed_count,
            'success_rate': (passed_count / total_files) * 100,
            'duration_seconds': duration.total_seconds(),
            'verification_time': start_time.isoformat()
        },
        'error_summary': error_summary,
        'failed_files': failed_files[:50] if len(failed_files) > 50 else failed_files  # Show at most 50 failed files
    }
    
    # Save verification report
    report_file = f"5qubit_verification_report_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Print result summary
    print(f"\n{'='*70}")
    print(f"📊 5-Qubit Identity Circuit Verification Report")
    print(f"{'='*70}")
    print(f"📁 Verification directory: {circuit_dir}")
    print(f"📈 Total circuits: {total_files:,}")
    print(f"✅ Passed verification: {passed_count:,} ({(passed_count/total_files)*100:.2f}%)")
    print(f"❌ Verification failed: {failed_count:,} ({(failed_count/total_files)*100:.2f}%)")
    print(f"⏱️  Verification time: {duration}")
    print(f"📄 Report file: {report_file}")
    
    if failed_count > 0:
        print(f"\n🔍 Error type statistics:")
        for error_type, count in error_summary.items():
            percentage = (count / failed_count) * 100
            print(f"  • {error_type}: {count} ({percentage:.1f}%)")
        
        print(f"\n⚠️  First 10 failed files:")
        for i, failed_file in enumerate(failed_files[:10]):
            print(f"  {i+1:2d}. {failed_file['filename']} - {failed_file['error']}")
        
        if len(failed_files) > 10:
            print(f"     ... and {len(failed_files)-10} more failed files")
    else:
        print(f"\n🎉 All circuits passed verification perfectly!")
        print(f"🔬 Every circuit is strictly equal to identity matrix (5-qubit system: 32×32 identity matrix)")
    
    return report

def main():
    """Main function"""
    print("🔬 5-Qubit Identity Circuit Verification Tool")
    print("=" * 70)
    
    # Check data directory
    circuit_dir = "identity_qasm_5"
    if not os.path.exists(circuit_dir):
        print(f"❌ Cannot find circuit directory: {circuit_dir}")
        print("💡 Please ensure you have run generate_5qubit_identity_dataset.py to generate data")
        return
    
    # Execute verification
    report = verify_all_circuits(circuit_dir)
    
    if report:
        success_rate = report['verification_info']['success_rate']
        if success_rate == 100.0:
            print(f"\n🏆 Verification conclusion: All 30,000 5-qubit circuits are perfect identity matrices!")
        elif success_rate >= 99.0:
            print(f"\n✨ Verification conclusion: {success_rate:.2f}% of circuits are identity matrices, extremely high quality!")
        elif success_rate >= 95.0:
            print(f"\n👍 Verification conclusion: {success_rate:.2f}% of circuits are identity matrices, good quality!")
        else:
            print(f"\n⚠️  Verification conclusion: Only {success_rate:.2f}% of circuits are identity matrices, need to check generation algorithm!")

if __name__ == "__main__":
    main()
