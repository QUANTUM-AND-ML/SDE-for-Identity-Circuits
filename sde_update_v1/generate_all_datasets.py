#!/usr/bin/env python3
"""
generate_all_datasets.py

Unified generation script: Generate 4-qubit, 5-qubit, 6-qubit identity quantum circuit datasets
"""

import os
import sys
import subprocess
from datetime import datetime

def run_generator(script_name, description):
    """Run specified dataset generation script"""
    print(f"\n{'='*70}")
    print(f"🚀 Starting {description}")
    print(f"Script: {script_name}")
    print(f"{'='*70}")
    
    start_time = datetime.now()
    
    try:
        # Run script
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=False, 
                              text=True, 
                              cwd=os.getcwd())
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        if result.returncode == 0:
            print(f"\n✅ {description} completed!")
            print(f"⏱️  Time elapsed: {duration}")
        else:
            print(f"\n❌ {description} failed!")
            print(f"Error code: {result.returncode}")
            return False
            
    except Exception as e:
        print(f"\n❌ Exception occurred while running {description}: {e}")
        return False
    
    return True

def main():
    """Main function: Interactive selection of which datasets to generate"""
    print("=" * 70)
    print("🔬 Quantum Circuit Identity Dataset Generation Tool")
    print("=" * 70)
    print("📊 Available dataset options:")
    print("  1. 4-qubit identity circuits (based on cllifford_bak.py - 10k circuits)")
    print("  2. 5-qubit identity circuits (30k circuits)")
    print("  3. 6-qubit identity circuits (60k circuits)")
    print("  4. Generate all datasets (1+3+6=100k circuits)")
    print("=" * 70)
    
    while True:
        try:
            choice = input("\n🔢 Please select dataset to generate (1-4): ").strip()
            
            if choice == "1":
                # 4-qubit dataset
                success = run_generator("cllifford_bak.py", "4-qubit identity circuit dataset generation")
                break
                
            elif choice == "2":
                # 5-qubit dataset
                success = run_generator("generate_5qubit_identity_dataset.py", "5-qubit identity circuit dataset generation")
                break
                
            elif choice == "3":
                # 6-qubit dataset
                success = run_generator("generate_6qubit_identity_dataset.py", "6-qubit identity circuit dataset generation")
                break
                
            elif choice == "4":
                # Generate all datasets
                print("\n🎯 Starting generation of all datasets...")
                total_start = datetime.now()
                
                datasets = [
                    ("cllifford_bak.py", "4-qubit identity circuit dataset generation"),
                    ("generate_5qubit_identity_dataset.py", "5-qubit identity circuit dataset generation"),
                    ("generate_6qubit_identity_dataset.py", "6-qubit identity circuit dataset generation")
                ]
                
                all_success = True
                for script, desc in datasets:
                    success = run_generator(script, desc)
                    if not success:
                        all_success = False
                        print(f"⚠️  {desc} failed, but continuing with other datasets...")
                
                total_end = datetime.now()
                total_duration = total_end - total_start
                
                print(f"\n🎉 All dataset generation completed!")
                print(f"⏱️  Total time: {total_duration}")
                
                if all_success:
                    print("✅ All datasets generated successfully")
                else:
                    print("⚠️  Some datasets failed to generate, please check error messages above")
                
                success = all_success
                break
                
            else:
                print("❌ Invalid choice, please enter 1-4")
                continue
                
        except KeyboardInterrupt:
            print("\n\n⏹️  User interrupted, exiting program")
            return
        except Exception as e:
            print(f"❌ Input processing error: {e}")
            continue
    
    # Display final results and directory information
    if success:
        print(f"\n📁 Dataset directory structure:")
        directories = []
        if choice in ["1", "4"]:
            directories.append("identity_qasm/          (4-qubit, ~10k files)")
        if choice in ["2", "4"]:
            directories.append("identity_5qubit_qasm/   (5-qubit, ~30k files)")
        if choice in ["3", "4"]:
            directories.append("identity_6qubit_qasm/   (6-qubit, ~60k files)")
        
        for directory in directories:
            print(f"  📂 {directory}")
        
        print(f"\n💡 Next steps:")
        print(f"  1. Use circuit_encoder.py to encode generated QASM files")
        print(f"  2. Use corresponding training scripts to train Score Network models")
        print(f"     - 5-qubit: train_score_network_5qubit.py")
        print(f"     - 6-qubit: train_score_network_6qubit.py")
        print(f"  3. Use trained models to generate new identity circuits")

if __name__ == "__main__":
    main()
