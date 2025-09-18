#!/usr/bin/env python3
"""
验证和过滤生成的PQC电路

本脚本验证生成的量子电路是否为恒等电路（单位阵），
并将验证正确的PQC保存到filtered_identity_results/文件夹中。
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
    检查QASM电路是否实现恒等操作
    
    Args:
        qasm_string (str): QASM代码字符串
        
    Returns:
        bool: 如果电路为恒等电路则返回True，否则返回False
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
        print(f"处理电路时出错: {e}")
        return False


def verify_qasm_file(file_path: str) -> bool:
    """
    从文件验证QASM电路是否为恒等电路
    
    Args:
        file_path (str): QASM文件路径
        
    Returns:
        bool: 如果电路为恒等电路则返回True，否则返回False
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            qasm_string = f.read()
        return is_identity_circuit(qasm_string)
    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {e}")
        return False


def verify_and_filter_circuits(input_dir: str, output_base_dir: str) -> Dict:
    """
    验证并过滤生成的量子电路
    
    Args:
        input_dir (str): 输入目录（包含生成的QASM文件）
        output_base_dir (str): 输出基础目录 (filtered_identity_results/)
        
    Returns:
        Dict: 验证结果统计
    """
    print(f"开始验证电路，输入目录: {input_dir}")
    print(f"输出目录: {output_base_dir}")
    
    # 创建输出目录结构
    successful_dir = os.path.join(output_base_dir, "successful_identity_circuits")
    failed_dir = os.path.join(output_base_dir, "failed_circuits")
    reports_dir = os.path.join(output_base_dir, "reports")
    
    for dir_path in [successful_dir, failed_dir, reports_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # 查找所有QASM文件
    qasm_pattern = os.path.join(input_dir, "*.qasm")
    qasm_files = glob.glob(qasm_pattern)
    
    if not qasm_files:
        print(f"在 {input_dir} 中没有找到QASM文件")
        return {"error": "未找到QASM文件"}
    
    print(f"找到 {len(qasm_files)} 个QASM文件")
    
    # 验证结果统计
    successful_count = 0
    failed_count = 0
    successful_files = []
    failed_files = []
    
    # 验证每个电路
    print("开始验证电路...")
    for qasm_file in tqdm(qasm_files, desc="验证进度"):
        filename = os.path.basename(qasm_file)
        is_identity = verify_qasm_file(qasm_file)
        
        if is_identity:
            # 复制成功的电路到成功目录
            dest_path = os.path.join(successful_dir, filename)
            shutil.copy2(qasm_file, dest_path)
            successful_files.append(filename)
            successful_count += 1
        else:
            # 复制失败的电路到失败目录
            dest_path = os.path.join(failed_dir, filename)
            shutil.copy2(qasm_file, dest_path)
            failed_files.append(filename)
            failed_count += 1
    
    # 计算统计信息
    total_count = len(qasm_files)
    success_rate = (successful_count / total_count) * 100 if total_count > 0 else 0
    
    # 生成验证报告
    verification_report = {
        "verification_timestamp": datetime.now().isoformat(),
        "input_directory": input_dir,
        "output_directory": output_base_dir,
        "total_circuits": total_count,
        "successful_circuits": successful_count,
        "failed_circuits": failed_count,
        "success_rate_percent": round(success_rate, 2),
        "successful_files": successful_files,
        "failed_files": failed_files[:100],  # 只保存前100个失败文件名（避免报告过大）
        "statistics": {
            "expected_success_rate": 7.0,  # 用户提到的预期成功率
            "actual_success_rate": round(success_rate, 2),
            "performance_vs_expected": "高于预期" if success_rate > 7.0 else "符合预期" if abs(success_rate - 7.0) < 1.0 else "低于预期"
        }
    }
    
    # 保存JSON报告
    json_report_path = os.path.join(reports_dir, "pqc_verification_report.json")
    with open(json_report_path, 'w', encoding='utf-8') as f:
        json.dump(verification_report, f, indent=2, ensure_ascii=False)
    
    # 生成Markdown报告
    md_report_path = os.path.join(reports_dir, "pqc_verification_report.md")
    generate_markdown_report(verification_report, md_report_path)
    
    # 打印结果摘要
    print(f"\n{'='*60}")
    print(f"验证完成！")
    print(f"总电路数: {total_count}")
    print(f"成功(恒等电路): {successful_count} ({success_rate:.1f}%)")
    print(f"失败(非恒等电路): {failed_count} ({100-success_rate:.1f}%)")
    print(f"成功的电路保存在: {successful_dir}")
    print(f"失败的电路保存在: {failed_dir}")
    print(f"验证报告保存在: {reports_dir}")
    print(f"{'='*60}")
    
    return verification_report


def generate_markdown_report(report_data: Dict, output_path: str):
    """生成Markdown格式的验证报告"""
    
    md_content = f"""# PQC恒等电路验证报告

## 验证概述

- **验证时间**: {report_data['verification_timestamp']}
- **输入目录**: `{report_data['input_directory']}`
- **输出目录**: `{report_data['output_directory']}`

## 验证结果统计

| 指标 | 数量 | 百分比 |
|------|------|-------|
| 总电路数 | {report_data['total_circuits']} | 100.0% |
| **成功(恒等电路)** | **{report_data['successful_circuits']}** | **{report_data['success_rate_percent']:.1f}%** |
| 失败(非恒等电路) | {report_data['failed_circuits']} | {100-report_data['success_rate_percent']:.1f}% |

## 性能分析

- **预期成功率**: {report_data['statistics']['expected_success_rate']:.1f}%
- **实际成功率**: {report_data['statistics']['actual_success_rate']:.1f}%
- **性能评估**: {report_data['statistics']['performance_vs_expected']}

## 文件分布

### 成功的恒等电路 ({report_data['successful_circuits']} 个)
成功验证为恒等电路的文件已保存到 `successful_identity_circuits/` 目录。

### 失败的电路 ({report_data['failed_circuits']} 个)
未通过恒等验证的电路已保存到 `failed_circuits/` 目录。

## 验证方法

本验证使用Qiskit库：
1. 将QASM字符串解析为量子电路
2. 计算电路的酉矩阵表示
3. 与相应维数的单位矩阵比较
4. 使用数值精度阈值 `atol=1e-10` 进行比较

## 结论

{'✅ 验证成功完成' if report_data['successful_circuits'] > 0 else '❌ 未发现有效的恒等电路'}

总共获得 **{report_data['successful_circuits']} 个有效的恒等PQC电路**，成功率为 **{report_data['success_rate_percent']:.1f}%**。
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(md_content)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="验证和过滤生成的PQC电路")
    parser.add_argument("--input_dir", type=str, 
                       default="score_network/generated_identity_6000",
                       help="输入目录（包含生成的QASM文件）")
    parser.add_argument("--output_dir", type=str, 
                       default="filtered_identity_results",
                       help="输出目录（filtered_identity_results/）")
    
    args = parser.parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.input_dir):
        print(f"错误：输入目录 {args.input_dir} 不存在")
        print("请等待推理代码完成电路生成，或检查路径是否正确")
        return
    
    # 运行验证和过滤
    try:
        result = verify_and_filter_circuits(args.input_dir, args.output_dir)
        
        if "error" not in result:
            print(f"\n🎉 验证完成！获得 {result['successful_circuits']} 个有效的恒等PQC电路")
        else:
            print(f"❌ 验证过程出现错误: {result['error']}")
            
    except Exception as e:
        print(f"❌ 验证过程中出现异常: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
