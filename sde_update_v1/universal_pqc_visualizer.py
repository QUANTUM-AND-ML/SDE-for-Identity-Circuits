#!/usr/bin/env python3
"""
通用PQC电路可视化程序
支持任意比特数的量子电路可视化，提供两种模式：
1. 按文件编号指定可视化
2. 随机可视化10个电路

作者: AI Assistant
日期: 2025年9月
"""

import os
import re
import glob
import random
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
import matplotlib.patches as mpatches
import matplotlib

# 设置字体，避免中文显示问题
try:
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    # 如果没有中文字体，使用英文标题
    pass
from typing import List, Dict, Tuple, Optional
import json


class QASMParser:
    """QASM文件解析器"""
    
    def __init__(self):
        self.qubit_count = 0
        self.gates = []
        
    def parse_qasm_file(self, file_path: str) -> Dict:
        """解析QASM文件并返回电路信息"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 提取量子比特数
            qreg_match = re.search(r'qreg\s+q\[(\d+)\]', content)
            if qreg_match:
                self.qubit_count = int(qreg_match.group(1))
            else:
                raise ValueError("无法找到量子寄存器定义")
            
            # 解析量子门
            self.gates = []
            lines = content.strip().split('\n')
            
            for line in lines:
                line = line.strip()
                if line and not line.startswith('OPENQASM') and not line.startswith('include') and not line.startswith('qreg'):
                    gate_info = self._parse_gate_line(line)
                    if gate_info:
                        self.gates.append(gate_info)
            
            return {
                'file_path': file_path,
                'qubit_count': self.qubit_count,
                'gates': self.gates,
                'gate_count': len(self.gates)
            }
            
        except Exception as e:
            print(f"解析文件 {file_path} 时出错: {e}")
            return None
    
    def _parse_gate_line(self, line: str) -> Optional[Dict]:
        """解析单行量子门操作"""
        line = line.rstrip(';')
        
        # 单比特门: h q[0], x q[1], y q[2], z q[3], s q[0], sdg q[1]
        single_qubit_pattern = r'(h|x|y|z|s|sdg)\s+q\[(\d+)\]'
        match = re.match(single_qubit_pattern, line)
        if match:
            gate_name, qubit = match.groups()
            return {
                'type': 'single',
                'gate': gate_name,
                'qubits': [int(qubit)]
            }
        
        # 双比特门: cx q[0],q[1]
        two_qubit_pattern = r'(cx|cz|cy)\s+q\[(\d+)\],q\[(\d+)\]'
        match = re.match(two_qubit_pattern, line)
        if match:
            gate_name, control, target = match.groups()
            return {
                'type': 'two',
                'gate': gate_name,
                'qubits': [int(control), int(target)]
            }
        
        return None


class CircuitVisualizer:
    """量子电路可视化器"""
    
    def __init__(self):
        self.colors = {
            'h': '#FF6B6B',      # 红色 - Hadamard
            'x': '#4ECDC4',      # 青色 - Pauli-X
            'y': '#45B7D1',      # 蓝色 - Pauli-Y  
            'z': '#96CEB4',      # 绿色 - Pauli-Z
            's': '#FFEAA7',      # 黄色 - S门
            'sdg': '#DDA0DD',    # 紫色 - S†门
            'cx': '#FF7675',     # 珊瑚色 - CNOT
            'cz': '#74B9FF',     # 浅蓝色 - CZ门
            'cy': '#00B894'      # 青绿色 - CY门
        }
        
    def visualize_circuit(self, circuit_info: Dict, save_path: Optional[str] = None, show: bool = True):
        """可视化量子电路"""
        if not circuit_info:
            print("电路信息为空，无法可视化")
            return
            
        qubit_count = circuit_info['qubit_count']
        gates = circuit_info['gates']
        file_name = os.path.basename(circuit_info['file_path'])
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(max(12, len(gates) * 0.8), max(6, qubit_count * 0.8)))
        
        # 计算门位置以便绘制分段线
        gate_positions = {}  # 记录每个量子比特上的门位置
        all_gate_positions = []  # 记录所有门的位置信息
        for i in range(qubit_count):
            gate_positions[i] = 0
            
        # 先计算所有门的位置
        for gate_idx, gate in enumerate(gates):
            if gate['type'] == 'single':
                qubit = gate['qubits'][0]
                x = gate_positions[qubit]
                y = qubit_count - 1 - qubit
                all_gate_positions.append({'x': x, 'y': y, 'type': 'single', 'gate': gate})
                gate_positions[qubit] += 1
            elif gate['type'] == 'two':
                control, target = gate['qubits']
                max_pos = max(gate_positions[control], gate_positions[target])
                x = max_pos
                control_y = qubit_count - 1 - control
                target_y = qubit_count - 1 - target
                all_gate_positions.append({
                    'x': x, 'control_y': control_y, 'target_y': target_y, 
                    'type': 'two', 'gate': gate
                })
                gate_positions[control] = x + 1
                gate_positions[target] = x + 1
        
        # 绘制分段的量子比特线（避开门的区域）
        max_x = max([max(gate_positions.values()) for _ in range(qubit_count)]) if gate_positions else 1
        self._draw_segmented_qubit_lines(ax, qubit_count, all_gate_positions, max_x)
        
        # 重置门位置计数器并绘制门
        for i in range(qubit_count):
            gate_positions[i] = 0
            
        for gate_idx, gate in enumerate(gates):
            if gate['type'] == 'single':
                self._draw_single_gate(ax, gate, gate_positions, qubit_count)
            elif gate['type'] == 'two':
                self._draw_two_gate(ax, gate, gate_positions, qubit_count)
        
        # 设置图形属性
        ax.set_xlim(-1, max([max(gate_positions.values()) for _ in range(qubit_count)]) + 1)
        ax.set_ylim(-0.5, qubit_count - 0.5)
        ax.set_aspect('equal')
        
        # 设置标题，如果中文字体不可用则使用英文
        try:
            title = f'量子电路可视化: {file_name}\n量子比特数: {qubit_count}, 门操作数: {len(gates)}'
            ax.set_title(title, fontsize=14, pad=20)
        except:
            title = f'Quantum Circuit Visualization: {file_name}\nQubits: {qubit_count}, Gates: {len(gates)}'
            ax.set_title(title, fontsize=14, pad=20)
        
        # 移除坐标轴
        ax.set_xticks([])
        ax.set_yticks([])
        
        # 添加图例
        self._add_legend(ax)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"电路图已保存到: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _draw_segmented_qubit_lines(self, ax, qubit_count, all_gate_positions, max_x):
        """绘制分段的量子比特线，避开门的位置"""
        for i in range(qubit_count):
            y = qubit_count - 1 - i
            ax.text(-0.5, y, f'q[{i}]', fontsize=12, ha='right', va='center')
            
            # 收集这条线上的门位置
            gate_x_positions = []
            for gate_pos in all_gate_positions:
                if gate_pos['type'] == 'single' and gate_pos['y'] == y:
                    gate_x_positions.append(gate_pos['x'])
                elif gate_pos['type'] == 'two':
                    if gate_pos['control_y'] == y or gate_pos['target_y'] == y:
                        gate_x_positions.append(gate_pos['x'])
            
            gate_x_positions = sorted(set(gate_x_positions))
            
            # 绘制分段线
            current_x = -0.3
            for gate_x in gate_x_positions:
                # 画到门之前的线段
                if current_x < gate_x - 0.4:
                    ax.plot([current_x, gate_x - 0.4], [y, y], 'k-', linewidth=1.5)
                # 跳过门的区域
                current_x = gate_x + 0.4
            
            # 画最后一段线
            if current_x < max_x + 0.5:
                ax.plot([current_x, max_x + 0.5], [y, y], 'k-', linewidth=1.5)
    
    def _draw_single_gate(self, ax, gate, gate_positions, qubit_count):
        """绘制单比特门"""
        qubit = gate['qubits'][0]
        gate_name = gate['gate']
        
        x = gate_positions[qubit]
        y = qubit_count - 1 - qubit
        
        # 绘制门的方框 - 增大尺寸，添加白色边框
        color = self.colors.get(gate_name, '#CCCCCC')
        
        # 白色背景，增加对比度
        bg_rect = FancyBboxPatch((x - 0.35, y - 0.2), 0.7, 0.4,
                                boxstyle="round,pad=0.03",
                                facecolor='white', edgecolor='black', linewidth=2)
        ax.add_patch(bg_rect)
        
        # 彩色门框
        gate_rect = FancyBboxPatch((x - 0.32, y - 0.17), 0.64, 0.34,
                                  boxstyle="round,pad=0.02",
                                  facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.add_patch(gate_rect)
        
        # 添加门标签 - 使用ASCII兼容字符，增大字体
        if gate_name == 'sdg':
            label = 'S+'  # 使用S+代替S†，避免字体兼容性问题
        else:
            label = gate_name.upper()
        ax.text(x, y, label, ha='center', va='center', fontsize=14, fontweight='bold', color='black')
        
        # 更新位置
        gate_positions[qubit] += 1
    
    def _draw_two_gate(self, ax, gate, gate_positions, qubit_count):
        """绘制双比特门"""
        control, target = gate['qubits']
        gate_name = gate['gate']
        
        # 确保两个量子比特在同一列
        max_pos = max(gate_positions[control], gate_positions[target])
        x = max_pos
        
        control_y = qubit_count - 1 - control
        target_y = qubit_count - 1 - target
        
        if gate_name == 'cx':
            # CNOT门：控制比特画圆点，目标比特画⊕
            # 连接线 - 先画，避免被门覆盖，使用浅灰色
            ax.plot([x, x], [min(control_y, target_y), max(control_y, target_y)], 
                   color='gray', linewidth=2.5, alpha=0.6)
            
            # 控制比特 - 增大尺寸，添加白色边框
            control_bg = Circle((x, control_y), 0.15, facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(control_bg)
            control_circle = Circle((x, control_y), 0.12, facecolor='black', edgecolor='black')
            ax.add_patch(control_circle)
            
            # 目标比特 - 增大尺寸，更清晰的⊕符号
            target_bg = Circle((x, target_y), 0.22, facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(target_bg)
            target_circle = Circle((x, target_y), 0.18, facecolor='white', 
                                 edgecolor='black', linewidth=2)
            ax.add_patch(target_circle)
            # ⊕符号
            ax.plot([x - 0.12, x + 0.12], [target_y, target_y], 'k-', linewidth=3)
            ax.plot([x, x], [target_y - 0.12, target_y + 0.12], 'k-', linewidth=3)
        
        else:  # cz, cy等其他双比特门
            # 连接线 - 使用浅灰色
            ax.plot([x, x], [min(control_y, target_y), max(control_y, target_y)], 
                   color='gray', linewidth=2.5, alpha=0.6)
            
            # 两个比特都画方框 - 增大尺寸，添加背景
            color = self.colors.get(gate_name, '#CCCCCC')
            
            # 控制比特
            bg1 = FancyBboxPatch((x - 0.2, control_y - 0.15), 0.4, 0.3,
                                boxstyle="round,pad=0.03",
                                facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(bg1)
            rect1 = FancyBboxPatch((x - 0.17, control_y - 0.12), 0.34, 0.24,
                                  boxstyle="round,pad=0.02",
                                  facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.8)
            ax.add_patch(rect1)
            ax.text(x, control_y, gate_name.upper(), ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='black')
            
            # 目标比特
            bg2 = FancyBboxPatch((x - 0.2, target_y - 0.15), 0.4, 0.3,
                                boxstyle="round,pad=0.03",
                                facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(bg2)
            rect2 = FancyBboxPatch((x - 0.17, target_y - 0.12), 0.34, 0.24,
                                  boxstyle="round,pad=0.02", 
                                  facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.8)
            ax.add_patch(rect2)
            ax.text(x, target_y, gate_name.upper(), ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='black')
        
        # 更新位置
        gate_positions[control] = x + 1
        gate_positions[target] = x + 1
    
    def _add_legend(self, ax):
        """添加图例"""
        legend_elements = []
        for gate, color in self.colors.items():
            # 使用ASCII兼容字符，避免字体问题
            if gate == 'sdg':
                label = 'S+'  # 使用S+代替S†
            else:
                label = gate.upper()
            legend_elements.append(mpatches.Patch(color=color, label=label))
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))


class DatasetExplorer:
    """数据集探索器"""
    
    def __init__(self, base_dir: str = "."):
        self.base_dir = base_dir
        self.dataset_dirs = self._find_dataset_directories()
        
    def _find_dataset_directories(self) -> Dict[str, str]:
        """查找所有数据集目录"""
        dirs = {}
        
        # 查找不同比特数的数据集
        patterns = [
            'filtered_identity_results_*qubit',
            'identity_qasm*',
            'all_successful_pqc',
            'test_verified_circuits'
        ]
        
        for pattern in patterns:
            found_dirs = glob.glob(os.path.join(self.base_dir, '**', pattern), recursive=True)
            for dir_path in found_dirs:
                if os.path.isdir(dir_path):
                    dir_name = os.path.basename(dir_path)
                    # 提取比特数信息
                    qubit_match = re.search(r'(\d+)qubit', dir_name)
                    if qubit_match:
                        qubit_num = qubit_match.group(1)
                        key = f"{qubit_num}qubit"
                    else:
                        key = dir_name
                    dirs[key] = dir_path
        
        return dirs
    
    def list_available_datasets(self):
        """列出可用的数据集"""
        print("=== 可用的数据集 ===")
        for i, (key, path) in enumerate(self.dataset_dirs.items(), 1):
            qasm_files = glob.glob(os.path.join(path, "*.qasm"))
            print(f"{i}. {key}: {len(qasm_files)} 个电路文件")
            print(f"   路径: {path}")
        print()
    
    def get_qasm_files(self, dataset_key: str) -> List[str]:
        """获取指定数据集的所有QASM文件"""
        if dataset_key not in self.dataset_dirs:
            return []
        
        dataset_path = self.dataset_dirs[dataset_key]
        return glob.glob(os.path.join(dataset_path, "*.qasm"))


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='通用PQC电路可视化程序')
    parser.add_argument('--mode', choices=['specific', 'random'], default='interactive',
                       help='可视化模式: specific(指定文件) 或 random(随机10个)')
    parser.add_argument('--dataset', type=str, help='数据集名称(如: 4qubit, 5qubit)')
    parser.add_argument('--file_number', type=int, help='指定可视化的文件编号')
    parser.add_argument('--output_dir', type=str, default='circuit_visualizations',
                       help='输出目录路径')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化组件
    explorer = DatasetExplorer()
    parser_obj = QASMParser()
    visualizer = CircuitVisualizer()
    
    print("=== 通用PQC电路可视化程序 ===")
    print("支持任意比特数的量子电路可视化\n")
    
    # 交互式模式
    if args.mode == 'interactive' or not args.dataset:
        while True:
            explorer.list_available_datasets()
            
            print("请选择操作:")
            print("1. 按文件编号可视化指定电路")
            print("2. 随机可视化10个电路")
            print("3. 退出程序")
            
            try:
                choice = input("\n请输入选择 (1-3): ").strip()
                
                if choice == '3':
                    print("程序退出。")
                    break
                elif choice in ['1', '2']:
                    # 选择数据集
                    datasets = list(explorer.dataset_dirs.keys())
                    print(f"\n请选择数据集 (1-{len(datasets)}):")
                    for i, dataset in enumerate(datasets, 1):
                        print(f"{i}. {dataset}")
                    
                    dataset_choice = int(input("数据集编号: ")) - 1
                    if 0 <= dataset_choice < len(datasets):
                        selected_dataset = datasets[dataset_choice]
                        qasm_files = explorer.get_qasm_files(selected_dataset)
                        
                        if not qasm_files:
                            print("该数据集中没有找到QASM文件。")
                            continue
                        
                        if choice == '1':
                            # 指定文件可视化
                            print(f"\n数据集 {selected_dataset} 包含 {len(qasm_files)} 个文件")
                            file_num = int(input("请输入文件编号 (1-{}): ".format(len(qasm_files))))
                            
                            if 1 <= file_num <= len(qasm_files):
                                selected_file = qasm_files[file_num - 1]
                                circuit_info = parser_obj.parse_qasm_file(selected_file)
                                
                                if circuit_info:
                                    output_path = os.path.join(args.output_dir, 
                                                             f"{selected_dataset}_circuit_{file_num}.png")
                                    visualizer.visualize_circuit(circuit_info, output_path)
                            else:
                                print("无效的文件编号。")
                        
                        elif choice == '2':
                            # 随机可视化10个
                            print(f"\n正在从数据集 {selected_dataset} 随机选择10个电路进行可视化...")
                            random_files = random.sample(qasm_files, min(10, len(qasm_files)))
                            
                            for i, file_path in enumerate(random_files, 1):
                                circuit_info = parser_obj.parse_qasm_file(file_path)
                                if circuit_info:
                                    output_path = os.path.join(args.output_dir,
                                                             f"{selected_dataset}_random_{i}.png")
                                    visualizer.visualize_circuit(circuit_info, output_path, show=False)
                            
                            print(f"完成！已生成 {len(random_files)} 个电路可视化图像。")
                    else:
                        print("无效的数据集选择。")
                else:
                    print("无效的选择，请重新输入。")
                    
            except (ValueError, KeyboardInterrupt):
                print("\n程序中断。")
                break
            except Exception as e:
                print(f"发生错误: {e}")
    
    # 命令行模式
    else:
        qasm_files = explorer.get_qasm_files(args.dataset)
        if not qasm_files:
            print(f"未找到数据集: {args.dataset}")
            return
        
        if args.mode == 'specific' and args.file_number:
            if 1 <= args.file_number <= len(qasm_files):
                selected_file = qasm_files[args.file_number - 1]
                circuit_info = parser_obj.parse_qasm_file(selected_file)
                
                if circuit_info:
                    output_path = os.path.join(args.output_dir,
                                             f"{args.dataset}_circuit_{args.file_number}.png")
                    visualizer.visualize_circuit(circuit_info, output_path)
        
        elif args.mode == 'random':
            random_files = random.sample(qasm_files, min(10, len(qasm_files)))
            for i, file_path in enumerate(random_files, 1):
                circuit_info = parser_obj.parse_qasm_file(file_path)
                if circuit_info:
                    output_path = os.path.join(args.output_dir,
                                             f"{args.dataset}_random_{i}.png")
                    visualizer.visualize_circuit(circuit_info, output_path, show=False)


if __name__ == "__main__":
    main()
