#!/usr/bin/env python3
"""
Verify 6-qubit Quantum Identity Circuits
Verify that all 6-qubit circuits in identity_qasm_6 directory are identity matrices
"""

import os
import glob
import time
import json
from datetime import datetime
from typing import Dict, List
from tqdm import tqdm
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def is_identity_circuit_6qubit(qasm_string: str) -> bool:
    """
    Check if a 6-qubit QASM circuit implements identity operation
    
    Args:
        qasm_string (str): QASM code string
        
    Returns:
        bool: True if the circuit is identity, False otherwise
    """
    try:
        # Convert QASM string to QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_string)
        
        # Confirm it's a 6-qubit circuit
        if circuit.num_qubits != 6:
            print(f"⚠️ Warning: Circuit is not 6-qubit, actual: {circuit.num_qubits} qubits")
            return False
        
        # Get circuit unitary matrix
        unitary = Operator(circuit).data
        
        # Create 6-qubit identity matrix (64x64)
        identity = np.eye(64, dtype=complex)
        
        # Check if circuit unitary is close to identity matrix (within numerical precision)
        return np.allclose(unitary, identity, atol=1e-8)
        
    except Exception as e:
        print(f"Error processing circuit: {e}")
        return False


def verify_6qubit_file(file_path: str) -> Dict:
    """
    Verify 6-qubit QASM circuit from file whether it's an identity circuit
    
    Args:
        file_path (str): QASM file path
        
    Returns:
        dict: Verification results
    """
    result = {
        'file_path': file_path,
        'filename': os.path.basename(file_path),
        'is_identity': False,
        'processing_time': 0,
        'error': None,
        'num_qubits': 0
    }
    
    start_time = time.time()
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            qasm_string = f.read()
        
        # Quick check for qubit count
        if 'qreg q[6]' not in qasm_string:
            result['error'] = 'Not a 6-qubit circuit'
            return result
        
        result['num_qubits'] = 6
        result['is_identity'] = is_identity_circuit_6qubit(qasm_string)
        
    except Exception as e:
        result['error'] = str(e)
    finally:
        result['processing_time'] = time.time() - start_time
    
    return result


def verify_all_6qubit_circuits(circuits_dir: str = "identity_qasm_6") -> Dict:
    """
    Verify all 6-qubit circuits
    
    Args:
        circuits_dir: 6-qubit circuits directory
        
    Returns:
        Verification result statistics
    """
    print(f"🔍 Starting verification of all 6-qubit circuits in {circuits_dir} directory...")
    print("="*80)
    
    # 查找所有QASM文件
    qasm_pattern = os.path.join(circuits_dir, "*.qasm")
    qasm_files = glob.glob(qasm_pattern)
    
    if not qasm_files:
        print(f"❌ No QASM files found in {circuits_dir}")
        return {"error": "No QASM files found"}
    
    print(f"📁 Found {len(qasm_files):,} QASM files")
    
    # 验证结果统计
    total_count = len(qasm_files)
    identity_count = 0
    non_identity_count = 0
    error_count = 0
    
    identity_files = []
    non_identity_files = []
    error_files = []
    
    # 处理时间统计
    start_time = time.time()
    processing_times = []
    
    # Verify each circuit individually (using tqdm to show progress bar)
    print("🚀 Starting circuit verification...")
    for qasm_file in tqdm(sorted(qasm_files), desc="Verifying 6-qubit circuits"):
        result = verify_6qubit_file(qasm_file)
        processing_times.append(result['processing_time'])
        
        if result['error']:
            error_count += 1
            error_files.append({
                'filename': result['filename'],
                'error': result['error']
            })
        elif result['is_identity']:
            identity_count += 1
            identity_files.append(result['filename'])
        else:
            non_identity_count += 1
            non_identity_files.append(result['filename'])
    
    total_processing_time = time.time() - start_time
    
    # 计算统计结果
    identity_rate = (identity_count / total_count) * 100 if total_count > 0 else 0
    non_identity_rate = (non_identity_count / total_count) * 100 if total_count > 0 else 0
    error_rate = (error_count / total_count) * 100 if total_count > 0 else 0
    
    # 生成验证报告
    verification_report = {
        "verification_metadata": {
            "verification_timestamp": datetime.now().isoformat(),
            "circuit_type": "6-qubit identity circuits",
            "directory": circuits_dir,
            "total_processing_time_seconds": total_processing_time,
            "total_processing_time_minutes": total_processing_time / 60,
            "average_processing_time_per_circuit": sum(processing_times) / len(processing_times) if processing_times else 0,
            "circuits_per_second": total_count / total_processing_time if total_processing_time > 0 else 0
        },
        "verification_results": {
            "total_circuits": total_count,
            "identity_circuits": identity_count,
            "non_identity_circuits": non_identity_count,
            "error_circuits": error_count,
            "identity_rate_percent": round(identity_rate, 2),
            "non_identity_rate_percent": round(non_identity_rate, 2),
            "error_rate_percent": round(error_rate, 2)
        },
        "detailed_results": {
            "identity_files": identity_files[:100],  # 只保存前100个文件名
            "non_identity_files": non_identity_files[:100],
            "error_files": error_files[:50],
            "total_identity_files": len(identity_files),
            "total_non_identity_files": len(non_identity_files),
            "total_error_files": len(error_files)
        },
        "performance_analysis": {
            "processing_efficiency": f"{total_count / (total_processing_time / 60):.1f} circuits/minute",
            "estimated_time_for_similar_dataset": f"{total_processing_time / total_count * 100000 / 3600:.2f} hours for 100k circuits",
            "matrix_size": "64x64 (6-qubit unitary)",
            "memory_per_circuit": "~32KB (complex128 matrix)",
        }
    }
    
    # Print detailed results
    print("\n" + "="*80)
    print("🎯 6-qubit Circuit Verification Results Summary")
    print("="*80)
    print(f"📁 Verification directory: {circuits_dir}")
    print(f"🔢 Total circuits: {total_count:,}")
    print(f"✅ Identity circuits: {identity_count:,} ({identity_rate:.2f}%)")
    print(f"❌ Non-identity circuits: {non_identity_count:,} ({non_identity_rate:.2f}%)")
    print(f"⚠️ Processing errors: {error_count:,} ({error_rate:.2f}%)")
    print()
    print(f"⏱️ Total processing time: {total_processing_time:.2f} seconds ({total_processing_time/60:.2f} minutes)")
    print(f"🚀 Processing speed: {verification_report['verification_metadata']['circuits_per_second']:.2f} circuits/second")
    print(f"📊 Average processing time per circuit: {verification_report['verification_metadata']['average_processing_time_per_circuit']:.4f} seconds")
    print("="*80)
    
    # Show example errors (if any)
    if error_files:
        print(f"\n⚠️ Found {len(error_files)} processing errors, examples:")
        for i, error in enumerate(error_files[:5], 1):
            print(f"   {i}. {error['filename']}: {error['error']}")
        if len(error_files) > 5:
            print(f"   ... and {len(error_files) - 5} more errors")
    
    # Show example non-identity circuits (if any)
    if non_identity_files:
        print(f"\n❌ Found {len(non_identity_files)} non-identity circuits, examples:")
        for i, filename in enumerate(non_identity_files[:10], 1):
            print(f"   {i}. {filename}")
        if len(non_identity_files) > 10:
            print(f"   ... and {len(non_identity_files) - 10} more files")
    
    # Final conclusion
    print(f"\n🏆 Verification conclusion:")
    if identity_count == total_count:
        print("🎉 Perfect! All 6-qubit circuits are identity matrices!")
    elif identity_rate >= 95:
        print(f"🌟 Excellent! {identity_rate:.1f}% of circuits are identity matrices, very high quality!")
    elif identity_rate >= 80:
        print(f"✅ Good! {identity_rate:.1f}% of circuits are identity matrices, acceptable quality.")
    elif identity_rate >= 50:
        print(f"⚠️ Average! Only {identity_rate:.1f}% of circuits are identity matrices, needs improvement.")
    else:
        print(f"❌ Poor! Only {identity_rate:.1f}% of circuits are identity matrices, need to regenerate.")
    
    print("="*80 + "\n")
    
    # Save detailed report to JSON file
    report_path = os.path.join(circuits_dir, "6qubit_verification_report.json")
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(verification_report, f, indent=2, ensure_ascii=False)
        print(f"📝 Detailed report saved to: {report_path}")
    except Exception as e:
        print(f"⚠️ Error saving report: {e}")
    
    return verification_report


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Verify 6-qubit quantum identity circuits")
    parser.add_argument("--dir", type=str, default="identity_qasm_6",
                       help="Directory path containing 6-qubit circuits")
    
    args = parser.parse_args()
    
    # Check if directory exists
    if not os.path.exists(args.dir):
        print(f"❌ Error: Directory {args.dir} does not exist")
        return 1
    
    # Run verification
    try:
        print("🚀 Starting 6-qubit quantum identity circuit verification program")
        print(f"📂 Target directory: {args.dir}")
        
        result = verify_all_6qubit_circuits(args.dir)
        
        if "error" not in result:
            success_rate = result['verification_results']['identity_rate_percent']
            if success_rate == 100:
                print("🎊 Verification completed perfectly! All circuits are identity matrices!")
            elif success_rate >= 90:
                print("🎉 Verification completed successfully! Most circuits are identity matrices!")
            else:
                print("✅ Verification completed, but found some circuits are not identity matrices.")
            return 0
        else:
            print(f"❌ Verification failed: {result['error']}")
            return 1
            
    except Exception as e:
        print(f"❌ Exception occurred during verification: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
