#!/usr/bin/env python3
"""
Verify that all circuits in all_successful_pqc directory are identity matrices
Use existing verification code to check all circuits
"""

import os
import glob
from datetime import datetime
from check_identity import check_identity_from_file
from tqdm import tqdm


def verify_all_successful_pqc(pqc_dir="all_successful_pqc"):
    """
    Verify that all circuits in all_successful_pqc directory are identity matrices
    
    Args:
        pqc_dir: Directory path containing PQC circuits
    
    Returns:
        dict: Verification result statistics
    """
    print(f"Starting verification of all PQC circuits in {pqc_dir} directory...")
    print("="*60)
    
    # Find all QASM files
    qasm_pattern = os.path.join(pqc_dir, "*.qasm")
    qasm_files = glob.glob(qasm_pattern)
    
    if not qasm_files:
        print(f"❌ No QASM files found in {pqc_dir}")
        return {"error": "No QASM files found"}
    
    print(f"📁 Found {len(qasm_files)} QASM files")
    
    # Verification result statistics
    total_count = len(qasm_files)
    identity_count = 0
    non_identity_count = 0
    error_count = 0
    
    identity_files = []
    non_identity_files = []
    error_files = []
    
    # Verify each circuit individually
    print("🔍 Starting circuit verification...")
    for qasm_file in tqdm(sorted(qasm_files), desc="Verification progress"):
        filename = os.path.basename(qasm_file)
        
        try:
            is_identity = check_identity_from_file(qasm_file)
            
            if is_identity:
                identity_count += 1
                identity_files.append(filename)
                status = "✅ [Identity]"
            else:
                non_identity_count += 1
                non_identity_files.append(filename)
                status = "❌ [Non-identity]"
                
        except Exception as e:
            error_count += 1
            error_files.append((filename, str(e)))
            status = f"⚠️ [Processing error: {str(e)}]"
        
        # Print progress every 50 verified files
        if (identity_count + non_identity_count + error_count) % 50 == 0:
            current = identity_count + non_identity_count + error_count
            progress = (current / total_count) * 100
            print(f"   Progress: {current}/{total_count} ({progress:.1f}%) - Current: {filename}")
    
    # Calculate statistical results
    identity_rate = (identity_count / total_count) * 100 if total_count > 0 else 0
    non_identity_rate = (non_identity_count / total_count) * 100 if total_count > 0 else 0
    error_rate = (error_count / total_count) * 100 if total_count > 0 else 0
    
    # Generate verification report
    verification_report = {
        "verification_timestamp": datetime.now().isoformat(),
        "directory": pqc_dir,
        "total_circuits": total_count,
        "identity_circuits": identity_count,
        "non_identity_circuits": non_identity_count,
        "error_circuits": error_count,
        "identity_rate_percent": round(identity_rate, 2),
        "non_identity_rate_percent": round(non_identity_rate, 2),
        "error_rate_percent": round(error_rate, 2),
        "identity_files": identity_files,
        "non_identity_files": non_identity_files,
        "error_files": error_files
    }
    
    # Print detailed results
    print("\n" + "="*60)
    print("🎯 Verification Results Summary")
    print("="*60)
    print(f"📁 Verification directory: {pqc_dir}")
    print(f"🔢 Total circuits: {total_count}")
    print(f"✅ Identity circuits: {identity_count} ({identity_rate:.1f}%)")
    print(f"❌ Non-identity circuits: {non_identity_count} ({non_identity_rate:.1f}%)")
    print(f"⚠️ Processing errors: {error_count} ({error_rate:.1f}%)")
    print("="*60)
    
    # If there are non-identity circuits, show detailed information
    if non_identity_files:
        print(f"\n❌ Found {len(non_identity_files)} non-identity circuits:")
        for i, filename in enumerate(non_identity_files[:10], 1):  # Show only first 10
            print(f"   {i}. {filename}")
        if len(non_identity_files) > 10:
            print(f"   ... and {len(non_identity_files) - 10} more files")
    
    # If there are errors, show error information
    if error_files:
        print(f"\n⚠️ Found {len(error_files)} processing errors:")
        for i, (filename, error) in enumerate(error_files[:5], 1):  # Show only first 5
            print(f"   {i}. {filename}: {error}")
        if len(error_files) > 5:
            print(f"   ... and {len(error_files) - 5} more errors")
    
    # Final conclusion
    print(f"\n🏆 Verification conclusion:")
    if identity_count == total_count:
        print("🎉 Congratulations! All circuits in all_successful_pqc directory are identity matrices!")
    elif identity_rate >= 95:
        print(f"✅ Most circuits ({identity_rate:.1f}%) are identity matrices, very high quality!")
    elif identity_rate >= 80:
        print(f"👍 Most circuits ({identity_rate:.1f}%) are identity matrices, good quality.")
    else:
        print(f"⚠️ Only {identity_rate:.1f}% of circuits are identity matrices, may need to check generation process.")
    
    print("="*60 + "\n")
    
    return verification_report


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Verify that all circuits in all_successful_pqc directory are identity matrices")
    parser.add_argument("--dir", type=str, default="all_successful_pqc",
                       help="Directory path containing PQC circuits")
    
    args = parser.parse_args()
    
    # Check if directory exists
    if not os.path.exists(args.dir):
        print(f"❌ Error: Directory {args.dir} does not exist")
        sys.exit(1)
    
    # Run verification
    try:
        result = verify_all_successful_pqc(args.dir)
        if "error" not in result:
            print("✅ Verification completed!")
        else:
            print(f"❌ Verification failed: {result['error']}")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Exception occurred during verification: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
