#!/usr/bin/env python3
"""
PQC Quantum Circuit Identity Matrix Filter

This script filters out Post-Quantum Cryptography (PQC) quantum circuits that successfully generate identity matrices after inference.
It can batch process large numbers of QASM circuit files, verify if they implement identity transformations, and generate detailed statistical reports.

Features:
1. Batch verification of QASM circuits for identity matrices
2. Generate detailed statistical analysis reports
3. Save successful identity circuits to dedicated directory
4. Support multi-threaded parallel processing for efficiency
5. Provide visualization results and performance analysis

Usage:
python pqc_identity_filter.py --input_dir ./score_network/generated_identity_qasm --output_dir ./filtered_identity_circuits
"""

import os
import sys
import glob
import json
import time
import numpy as np
import argparse
import threading
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

# Import existing verification functions
from check_identity import is_identity_circuit, check_identity_from_file


class PQCIdentityFilter:
    """Main class for PQC quantum circuit identity matrix filter"""
    
    def __init__(self, input_dir: str, output_dir: str = "filtered_identity_circuits", 
                 parallel_workers: int = None, verbose: bool = True):
        """
        Initialize the filter
        
        Args:
            input_dir: Input QASM circuit directory
            output_dir: Output filtered results directory
            parallel_workers: Number of parallel processing threads (None for auto-detection)
            verbose: Whether to output detailed information
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.parallel_workers = parallel_workers or min(32, os.cpu_count() + 4)
        self.verbose = verbose
        
        # Create output directory structure
        self.setup_output_directories()
        
        # Statistical data
        self.stats = {
            'total_circuits': 0,
            'identity_circuits': 0,
            'non_identity_circuits': 0,
            'error_circuits': 0,
            'processing_time': 0,
            'gate_statistics': defaultdict(int),
            'circuit_complexity': [],
            'identity_rates_by_complexity': {},
            'two_qubit_gate_analysis': defaultdict(list),
            'error_details': []
        }
        
        # Result storage
        self.identity_circuits = []      # Successful identity circuits
        self.non_identity_circuits = []  # Non-identity circuits
        self.error_circuits = []         # Error circuits
        
    def setup_output_directories(self):
        """Set up output directory structure"""
        directories = [
            self.output_dir,
            self.output_dir / "successful_identity_circuits",
            self.output_dir / "failed_circuits", 
            self.output_dir / "reports",
            self.output_dir / "visualizations"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            
        if self.verbose:
            print(f"✅ Output directory structure created: {self.output_dir}")
    
    def get_qasm_files(self) -> List[Path]:
        """Get list of all QASM files"""
        qasm_files = list(self.input_dir.glob("*.qasm"))
        
        if not qasm_files:
            print(f"⚠️  No QASM files found in directory {self.input_dir}")
            return []
            
        if self.verbose:
            print(f"📁 Found {len(qasm_files)} QASM files")
            
        return sorted(qasm_files)
    
    def analyze_circuit_structure(self, qasm_file: Path) -> Dict:
        """Analyze structural characteristics of a single circuit"""
        try:
            with open(qasm_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            lines = content.strip().split('\n')
            gates = [line.strip() for line in lines if line.strip() and 
                    not line.startswith('OPENQASM') and 
                    not line.startswith('include') and 
                    not line.startswith('qreg')]
            
            # 门类型统计
            gate_types = defaultdict(int)
            two_qubit_gates = 0
            single_qubit_gates = 0
            
            for gate_line in gates:
                if gate_line.strip():
                    gate_parts = gate_line.strip().split()
                    if gate_parts:
                        gate_name = gate_parts[0].rstrip(';')
                        gate_types[gate_name] += 1
                        
                        # 统计双量子比特门和单量子比特门
                        if gate_name in ['cx', 'cz', 'cnot', 'swap']:
                            two_qubit_gates += 1
                        elif gate_name in ['x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg']:
                            single_qubit_gates += 1
            
            return {
                'file_path': str(qasm_file),
                'total_gates': len(gates),
                'gate_types': dict(gate_types),
                'two_qubit_gates': two_qubit_gates,
                'single_qubit_gates': single_qubit_gates,
                'complexity_score': two_qubit_gates * 2 + single_qubit_gates,
                'content': content
            }
            
        except Exception as e:
            return {
                'file_path': str(qasm_file),
                'error': str(e),
                'total_gates': 0,
                'gate_types': {},
                'two_qubit_gates': 0,
                'single_qubit_gates': 0,
                'complexity_score': 0,
                'content': ''
            }
    
    def process_single_circuit(self, qasm_file: Path) -> Dict:
        """处理单个电路文件"""
        result = {
            'file_path': str(qasm_file),
            'filename': qasm_file.name,
            'is_identity': False,
            'processing_time': 0,
            'error': None,
            'structure': {}
        }
        
        start_time = time.time()
        
        try:
            # 分析电路结构
            structure = self.analyze_circuit_structure(qasm_file)
            result['structure'] = structure
            
            # 验证是否为单位阵
            if 'error' not in structure:
                is_identity = check_identity_from_file(str(qasm_file))
                result['is_identity'] = is_identity
            else:
                result['error'] = structure['error']
                
        except Exception as e:
            result['error'] = str(e)
            
        result['processing_time'] = time.time() - start_time
        return result
    
    def filter_circuits_parallel(self, qasm_files: List[Path]) -> None:
        """并行筛选电路"""
        if self.verbose:
            print(f"🚀 开始并行处理 {len(qasm_files)} 个电路 (使用 {self.parallel_workers} 个工作线程)")
        
        start_time = time.time()
        self.stats['total_circuits'] = len(qasm_files)
        
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            # 提交所有任务
            future_to_file = {executor.submit(self.process_single_circuit, qasm_file): qasm_file 
                            for qasm_file in qasm_files}
            
            # 处理结果
            processed = 0
            for future in future_to_file:
                try:
                    result = future.result()
                    self.process_result(result)
                    
                    processed += 1
                    if self.verbose and processed % 50 == 0:
                        progress = (processed / len(qasm_files)) * 100
                        print(f"⏳ 进度: {processed}/{len(qasm_files)} ({progress:.1f}%)")
                        
                except Exception as e:
                    qasm_file = future_to_file[future]
                    error_result = {
                        'file_path': str(qasm_file),
                        'filename': qasm_file.name,
                        'is_identity': False,
                        'error': str(e),
                        'structure': {}
                    }
                    self.process_result(error_result)
        
        self.stats['processing_time'] = time.time() - start_time
        
        if self.verbose:
            print(f"✅ 并行处理完成，耗时: {self.stats['processing_time']:.2f}秒")
    
    def process_result(self, result: Dict) -> None:
        """处理单个电路的筛选结果"""
        if result['error']:
            self.error_circuits.append(result)
            self.stats['error_circuits'] += 1
            self.stats['error_details'].append({
                'file': result['filename'],
                'error': result['error']
            })
        elif result['is_identity']:
            self.identity_circuits.append(result)
            self.stats['identity_circuits'] += 1
            # 更新门统计
            if 'gate_types' in result['structure']:
                for gate, count in result['structure']['gate_types'].items():
                    self.stats['gate_statistics'][gate] += count
        else:
            self.non_identity_circuits.append(result)
            self.stats['non_identity_circuits'] += 1
        
        # 复杂度统计
        if 'structure' in result and 'complexity_score' in result['structure']:
            complexity = result['structure']['complexity_score']
            self.stats['circuit_complexity'].append(complexity)
            
            # 按复杂度分组的单位阵成功率
            complexity_group = complexity // 10 * 10  # 按10分组
            if complexity_group not in self.stats['identity_rates_by_complexity']:
                self.stats['identity_rates_by_complexity'][complexity_group] = {'total': 0, 'identity': 0}
            
            self.stats['identity_rates_by_complexity'][complexity_group]['total'] += 1
            if result['is_identity']:
                self.stats['identity_rates_by_complexity'][complexity_group]['identity'] += 1
            
            # 双量子比特门分析
            if 'two_qubit_gates' in result['structure']:
                two_qubit_count = result['structure']['two_qubit_gates']
                self.stats['two_qubit_gate_analysis'][two_qubit_count].append(result['is_identity'])
    
    def save_successful_circuits(self) -> None:
        """保存成功的单位阵电路"""
        successful_dir = self.output_dir / "successful_identity_circuits"
        
        if self.verbose:
            print(f"💾 保存 {len(self.identity_circuits)} 个成功的单位阵电路到 {successful_dir}")
        
        # 保存成功的电路文件
        for i, circuit in enumerate(self.identity_circuits, 1):
            source_file = Path(circuit['file_path'])
            dest_file = successful_dir / f"identity_{i:03d}_{source_file.name}"
            
            try:
                if 'content' in circuit['structure']:
                    with open(dest_file, 'w', encoding='utf-8') as f:
                        f.write(circuit['structure']['content'])
                else:
                    # 如果没有content，直接复制文件
                    import shutil
                    shutil.copy2(source_file, dest_file)
            except Exception as e:
                print(f"⚠️  保存文件 {dest_file} 时出错: {e}")
        
        # 保存成功电路的详细信息
        success_info = {
            'summary': {
                'total_successful_circuits': len(self.identity_circuits),
                'success_rate': len(self.identity_circuits) / self.stats['total_circuits'] * 100,
                'average_processing_time': sum(c.get('processing_time', 0) for c in self.identity_circuits) / len(self.identity_circuits) if self.identity_circuits else 0
            },
            'circuits': []
        }
        
        for circuit in self.identity_circuits:
            circuit_info = {
                'original_file': circuit['filename'],
                'total_gates': circuit['structure'].get('total_gates', 0),
                'gate_types': circuit['structure'].get('gate_types', {}),
                'two_qubit_gates': circuit['structure'].get('two_qubit_gates', 0),
                'single_qubit_gates': circuit['structure'].get('single_qubit_gates', 0),
                'complexity_score': circuit['structure'].get('complexity_score', 0),
                'processing_time': circuit.get('processing_time', 0)
            }
            success_info['circuits'].append(circuit_info)
        
        with open(successful_dir / "successful_circuits_info.json", 'w', encoding='utf-8') as f:
            json.dump(success_info, f, indent=2, ensure_ascii=False)
    
    def generate_detailed_report(self) -> None:
        """生成详细的统计报告"""
        report_dir = self.output_dir / "reports"
        
        # 计算各种统计指标
        total = self.stats['total_circuits']
        identity_rate = (self.stats['identity_circuits'] / total * 100) if total > 0 else 0
        error_rate = (self.stats['error_circuits'] / total * 100) if total > 0 else 0
        
        # 生成主报告
        report = {
            'filter_summary': {
                'timestamp': datetime.now().isoformat(),
                'input_directory': str(self.input_dir),
                'output_directory': str(self.output_dir),
                'processing_time_seconds': self.stats['processing_time'],
                'parallel_workers': self.parallel_workers
            },
            'circuit_statistics': {
                'total_circuits_processed': total,
                'successful_identity_circuits': self.stats['identity_circuits'],
                'failed_non_identity_circuits': self.stats['non_identity_circuits'],
                'error_circuits': self.stats['error_circuits'],
                'identity_success_rate_percentage': round(identity_rate, 2),
                'error_rate_percentage': round(error_rate, 2)
            },
            'performance_metrics': {
                'average_processing_time_per_circuit': self.stats['processing_time'] / total if total > 0 else 0,
                'circuits_per_second': total / self.stats['processing_time'] if self.stats['processing_time'] > 0 else 0,
                'total_processing_time_minutes': self.stats['processing_time'] / 60
            },
            'gate_usage_statistics': dict(self.stats['gate_statistics']),
            'complexity_analysis': {
                'circuit_complexity_distribution': self.stats['circuit_complexity'],
                'average_complexity': np.mean(self.stats['circuit_complexity']) if self.stats['circuit_complexity'] else 0,
                'max_complexity': max(self.stats['circuit_complexity']) if self.stats['circuit_complexity'] else 0,
                'min_complexity': min(self.stats['circuit_complexity']) if self.stats['circuit_complexity'] else 0
            },
            'success_rate_by_complexity': {},
            'two_qubit_gate_analysis': {},
            'error_analysis': {
                'total_errors': len(self.stats['error_details']),
                'error_details': self.stats['error_details']
            }
        }
        
        # 按复杂度的成功率分析
        for complexity_group, data in self.stats['identity_rates_by_complexity'].items():
            success_rate = (data['identity'] / data['total'] * 100) if data['total'] > 0 else 0
            report['success_rate_by_complexity'][f'complexity_{complexity_group}-{complexity_group+9}'] = {
                'total_circuits': data['total'],
                'successful_circuits': data['identity'],
                'success_rate_percentage': round(success_rate, 2)
            }
        
        # 双量子比特门分析
        for gate_count, results in self.stats['two_qubit_gate_analysis'].items():
            success_count = sum(results)
            total_count = len(results)
            success_rate = (success_count / total_count * 100) if total_count > 0 else 0
            report['two_qubit_gate_analysis'][f'{gate_count}_two_qubit_gates'] = {
                'total_circuits': total_count,
                'successful_circuits': success_count,
                'success_rate_percentage': round(success_rate, 2)
            }
        
        # 保存主报告
        with open(report_dir / "pqc_filter_report.json", 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 生成Markdown报告
        self.generate_markdown_report(report, report_dir)
        
        if self.verbose:
            print(f"📊 详细报告已生成: {report_dir}")
            self.print_summary_report(report)
    
    def generate_markdown_report(self, report_data: Dict, report_dir: Path) -> None:
        """生成Markdown格式的报告"""
        markdown_content = f"""# PQC量子电路单位阵筛选报告

## 📋 筛选概要

- **处理时间**: {report_data['filter_summary']['timestamp']}
- **输入目录**: `{report_data['filter_summary']['input_directory']}`
- **输出目录**: `{report_data['filter_summary']['output_directory']}`
- **处理耗时**: {report_data['filter_summary']['processing_time_seconds']:.2f} 秒
- **并行线程数**: {report_data['filter_summary']['parallel_workers']}

## 📊 电路统计

| 指标 | 数量 | 百分比 |
|------|------|---------|
| 总处理电路数 | {report_data['circuit_statistics']['total_circuits_processed']} | 100.0% |
| ✅ 成功单位阵电路 | {report_data['circuit_statistics']['successful_identity_circuits']} | {report_data['circuit_statistics']['identity_success_rate_percentage']}% |
| ❌ 非单位阵电路 | {report_data['circuit_statistics']['failed_non_identity_circuits']} | {100 - report_data['circuit_statistics']['identity_success_rate_percentage'] - report_data['circuit_statistics']['error_rate_percentage']:.1f}% |
| ⚠️ 处理错误电路 | {report_data['circuit_statistics']['error_circuits']} | {report_data['circuit_statistics']['error_rate_percentage']}% |

## ⚡ 性能指标

- **平均单电路处理时间**: {report_data['performance_metrics']['average_processing_time_per_circuit']:.4f} 秒
- **处理速度**: {report_data['performance_metrics']['circuits_per_second']:.2f} 电路/秒
- **总处理时间**: {report_data['performance_metrics']['total_processing_time_minutes']:.2f} 分钟

## 🔧 门类型使用统计

"""
        
        for gate, count in sorted(report_data['gate_usage_statistics'].items()):
            markdown_content += f"- **{gate}**: {count} 次使用\n"
        
        markdown_content += f"""
## 📈 复杂度分析

- **平均复杂度**: {report_data['complexity_analysis']['average_complexity']:.2f}
- **最大复杂度**: {report_data['complexity_analysis']['max_complexity']}
- **最小复杂度**: {report_data['complexity_analysis']['min_complexity']}

### 按复杂度区间的成功率

"""
        
        for complexity_range, data in sorted(report_data['success_rate_by_complexity'].items()):
            markdown_content += f"- **{complexity_range}**: {data['successful_circuits']}/{data['total_circuits']} ({data['success_rate_percentage']}%)\n"
        
        markdown_content += "\n### 按双量子比特门数量的成功率\n\n"
        
        for gate_analysis, data in sorted(report_data['two_qubit_gate_analysis'].items()):
            markdown_content += f"- **{gate_analysis}**: {data['successful_circuits']}/{data['total_circuits']} ({data['success_rate_percentage']}%)\n"
        
        if report_data['error_analysis']['total_errors'] > 0:
            markdown_content += f"""
## ⚠️ 错误分析

共发现 {report_data['error_analysis']['total_errors']} 个处理错误：

"""
            for error in report_data['error_analysis']['error_details'][:10]:  # 只显示前10个错误
                markdown_content += f"- **{error['file']}**: {error['error']}\n"
        
        markdown_content += f"""
---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(report_dir / "pqc_filter_report.md", 'w', encoding='utf-8') as f:
            f.write(markdown_content)
    
    def print_summary_report(self, report_data: Dict) -> None:
        """打印摘要报告到控制台"""
        print("\n" + "="*80)
        print("🎯 PQC量子电路单位阵筛选结果摘要")
        print("="*80)
        
        stats = report_data['circuit_statistics']
        print(f"📁 总处理电路数: {stats['total_circuits_processed']}")
        print(f"✅ 成功单位阵电路: {stats['successful_identity_circuits']} ({stats['identity_success_rate_percentage']}%)")
        print(f"❌ 非单位阵电路: {stats['failed_non_identity_circuits']}")
        print(f"⚠️ 处理错误电路: {stats['error_circuits']} ({stats['error_rate_percentage']}%)")
        
        perf = report_data['performance_metrics']
        print(f"\n⚡ 处理性能:")
        print(f"   总处理时间: {perf['total_processing_time_minutes']:.2f} 分钟")
        print(f"   处理速度: {perf['circuits_per_second']:.2f} 电路/秒")
        
        print(f"\n📊 复杂度分析:")
        complexity = report_data['complexity_analysis']
        print(f"   平均复杂度: {complexity['average_complexity']:.2f}")
        print(f"   复杂度范围: {complexity['min_complexity']} - {complexity['max_complexity']}")
        
        print(f"\n🎯 结果文件位置:")
        print(f"   成功电路目录: {self.output_dir / 'successful_identity_circuits'}")
        print(f"   详细报告目录: {self.output_dir / 'reports'}")
        print("="*80 + "\n")
    
    def create_visualizations(self) -> None:
        """Create visualization charts"""
        if not self.identity_circuits and not self.non_identity_circuits:
            return
            
        viz_dir = self.output_dir / "visualizations"
        
        try:
            # Set English fonts to avoid Chinese display issues
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 1. Filter results pie chart
            self.create_filter_results_pie_chart(viz_dir)
            
            # 2. Complexity distribution histogram
            self.create_complexity_distribution_histogram(viz_dir)
            
            # 3. Gate usage statistics bar chart
            self.create_gate_usage_bar_chart(viz_dir)
            
            # 4. Success rate trend by complexity
            self.create_success_rate_trend(viz_dir)
            
            if self.verbose:
                print(f"📈 Visualization charts generated: {viz_dir}")
                
        except Exception as e:
            print(f"⚠️  Error generating visualization charts: {e}")
    
    def create_filter_results_pie_chart(self, viz_dir: Path) -> None:
        """Create filter results pie chart"""
        labels = ['Successful Identity', 'Non-Identity', 'Processing Error']
        sizes = [self.stats['identity_circuits'], 
                self.stats['non_identity_circuits'], 
                self.stats['error_circuits']]
        colors = ['#2ecc71', '#e74c3c', '#f39c12']
        
        plt.figure(figsize=(10, 8))
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('PQC Quantum Circuit Filtering Results Distribution', fontsize=16, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(viz_dir / "filter_results_pie_chart.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_complexity_distribution_histogram(self, viz_dir: Path) -> None:
        """Create complexity distribution histogram"""
        if not self.stats['circuit_complexity']:
            return
            
        plt.figure(figsize=(12, 8))
        plt.hist(self.stats['circuit_complexity'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Circuit Complexity Score', fontsize=12)
        plt.ylabel('Number of Circuits', fontsize=12)
        plt.title('Quantum Circuit Complexity Distribution', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(viz_dir / "complexity_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_gate_usage_bar_chart(self, viz_dir: Path) -> None:
        """Create gate usage statistics bar chart"""
        if not self.stats['gate_statistics']:
            return
            
        gates = list(self.stats['gate_statistics'].keys())
        counts = list(self.stats['gate_statistics'].values())
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(gates, counts, color='lightcoral', alpha=0.8)
        plt.xlabel('Gate Type', fontsize=12)
        plt.ylabel('Usage Count', fontsize=12)
        plt.title('Gate Type Usage Statistics in Successful Identity Circuits', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(viz_dir / "gate_usage_statistics.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_success_rate_trend(self, viz_dir: Path) -> None:
        """Create success rate trend by complexity chart"""
        if not self.stats['identity_rates_by_complexity']:
            return
        
        complexity_groups = sorted(self.stats['identity_rates_by_complexity'].keys())
        success_rates = []
        
        for group in complexity_groups:
            data = self.stats['identity_rates_by_complexity'][group]
            rate = (data['identity'] / data['total'] * 100) if data['total'] > 0 else 0
            success_rates.append(rate)
        
        plt.figure(figsize=(12, 8))
        plt.plot(complexity_groups, success_rates, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Complexity Range', fontsize=12)
        plt.ylabel('Identity Success Rate (%)', fontsize=12)
        plt.title('Identity Success Rate Trend by Circuit Complexity', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 105)
        
        # Add value labels
        for i, rate in enumerate(success_rates):
            plt.text(complexity_groups[i], rate + 2, f'{rate:.1f}%', 
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(viz_dir / "success_rate_trend.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def run_filter(self) -> Dict:
        """Run complete filtering process"""
        print("🚀 Starting PQC quantum circuit identity matrix filter")
        print(f"📂 Input directory: {self.input_dir}")
        print(f"📁 Output directory: {self.output_dir}")
        
        # 1. Get QASM file list
        qasm_files = self.get_qasm_files()
        if not qasm_files:
            print("❌ No QASM files found, exiting program")
            return {}
        
        # 2. Parallel circuit filtering
        self.filter_circuits_parallel(qasm_files)
        
        # 3. Save successful circuits
        if self.identity_circuits:
            self.save_successful_circuits()
        
        # 4. Generate detailed report
        self.generate_detailed_report()
        
        # 5. Create visualization charts
        self.create_visualizations()
        
        # 6. Update todo status
        self.update_todos()
        
        return {
            'total_circuits': self.stats['total_circuits'],
            'identity_circuits': self.stats['identity_circuits'],
            'non_identity_circuits': self.stats['non_identity_circuits'],
            'error_circuits': self.stats['error_circuits'],
            'success_rate': self.stats['identity_circuits'] / self.stats['total_circuits'] * 100 if self.stats['total_circuits'] > 0 else 0,
            'processing_time': self.stats['processing_time']
        }
    
    def update_todos(self) -> None:
        """更新todo任务状态"""
        # 这个方法会在主函数中通过todo_write工具更新


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="PQC Quantum Circuit Identity Matrix Filter")
    parser.add_argument("--input_dir", type=str, 
                       default="./score_network/generated_identity_qasm",
                       help="Input QASM circuit directory")
    parser.add_argument("--output_dir", type=str, 
                       default="./filtered_identity_circuits",
                       help="Output filtered results directory")
    parser.add_argument("--workers", type=int, default=None,
                       help="Number of parallel processing threads (default: auto-detect)")
    parser.add_argument("--quiet", action="store_true",
                       help="Quiet mode, reduce output information")
    
    args = parser.parse_args()
    
    # Create filter instance
    filter_instance = PQCIdentityFilter(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        parallel_workers=args.workers,
        verbose=not args.quiet
    )
    
    # Run filtering process
    results = filter_instance.run_filter()
    
    if results:
        print("✅ PQC quantum circuit identity matrix filtering completed!")
        return results
    else:
        print("❌ Error occurred during filtering process")
        return None


if __name__ == "__main__":
    main()
