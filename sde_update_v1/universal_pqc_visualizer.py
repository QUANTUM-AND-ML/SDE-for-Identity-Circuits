#!/usr/bin/env python3
"""
Universal PQC Circuit Visualizer
Supports quantum circuit visualization for any number of qubits, providing two modes:
1. Specify visualization by file number
2. Randomly visualize 10 circuits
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

# Set fonts to avoid Chinese display issues
try:
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    # If no Chinese fonts, use English titles
    pass
from typing import List, Dict, Tuple, Optional
import json


class QASMParser:
    """QASM file parser"""
    
    def __init__(self):
        self.qubit_count = 0
        self.gates = []
        
    def parse_qasm_file(self, file_path: str) -> Dict:
        """Parse QASM file and return circuit information"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract qubit count
            qreg_match = re.search(r'qreg\s+q\[(\d+)\]', content)
            if qreg_match:
                self.qubit_count = int(qreg_match.group(1))
            else:
                raise ValueError("Cannot find quantum register definition")
            
            # Parse quantum gates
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
            print(f"Error parsing file {file_path}: {e}")
            return None
    
    def _parse_gate_line(self, line: str) -> Optional[Dict]:
        """Parse single-line quantum gate operations"""
        line = line.rstrip(';')
        
        # Single-qubit gates: h q[0], x q[1], y q[2], z q[3], s q[0], sdg q[1]
        single_qubit_pattern = r'(h|x|y|z|s|sdg)\s+q\[(\d+)\]'
        match = re.match(single_qubit_pattern, line)
        if match:
            gate_name, qubit = match.groups()
            return {
                'type': 'single',
                'gate': gate_name,
                'qubits': [int(qubit)]
            }
        
        # Two-qubit gates: cx q[0],q[1]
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
    """Quantum circuit visualizer"""
    
    def __init__(self):
        self.colors = {
            'h': '#FF6B6B',      # Red - Hadamard
            'x': '#4ECDC4',      # Cyan - Pauli-X
            'y': '#45B7D1',      # Blue - Pauli-Y  
            'z': '#96CEB4',      # Green - Pauli-Z
            's': '#FFEAA7',      # Yellow - S gate
            'sdg': '#DDA0DD',    # Purple - S† gate
            'cx': '#FF7675',     # Coral - CNOT
            'cz': '#74B9FF',     # Light blue - CZ gate
            'cy': '#00B894'      # Cyan green - CY gate
        }
        
    def visualize_circuit(self, circuit_info: Dict, save_path: Optional[str] = None, show: bool = True):
        """Visualize quantum circuit"""
        if not circuit_info:
            print("Circuit information is empty, cannot visualize")
            return
            
        qubit_count = circuit_info['qubit_count']
        gates = circuit_info['gates']
        file_name = os.path.basename(circuit_info['file_path'])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(max(12, len(gates) * 0.8), max(6, qubit_count * 0.8)))
        
        # Calculate gate positions for drawing segmented lines
        gate_positions = {}  # Record gate positions for each qubit
        all_gate_positions = []  # Record position information for all gates
        for i in range(qubit_count):
            gate_positions[i] = 0
            
        # First calculate positions for all gates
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
        
        # Draw segmented qubit lines (avoiding gate areas)
        max_x = max([max(gate_positions.values()) for _ in range(qubit_count)]) if gate_positions else 1
        self._draw_segmented_qubit_lines(ax, qubit_count, all_gate_positions, max_x)
        
        # Reset gate position counters and draw gates
        for i in range(qubit_count):
            gate_positions[i] = 0
            
        for gate_idx, gate in enumerate(gates):
            if gate['type'] == 'single':
                self._draw_single_gate(ax, gate, gate_positions, qubit_count)
            elif gate['type'] == 'two':
                self._draw_two_gate(ax, gate, gate_positions, qubit_count)
        
        # Set figure properties
        ax.set_xlim(-1, max([max(gate_positions.values()) for _ in range(qubit_count)]) + 1)
        ax.set_ylim(-0.5, qubit_count - 0.5)
        ax.set_aspect('equal')
        
        # Set title, use English if Chinese fonts not available
        try:
            title = f'Quantum Circuit Visualization: {file_name}\nQubits: {qubit_count}, Gates: {len(gates)}'
            ax.set_title(title, fontsize=14, pad=20)
        except:
            title = f'Quantum Circuit Visualization: {file_name}\nQubits: {qubit_count}, Gates: {len(gates)}'
            ax.set_title(title, fontsize=14, pad=20)
        
        # Remove coordinate axes
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add legend
        self._add_legend(ax)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Circuit diagram saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _draw_segmented_qubit_lines(self, ax, qubit_count, all_gate_positions, max_x):
        """Draw segmented qubit lines, avoiding gate positions"""
        for i in range(qubit_count):
            y = qubit_count - 1 - i
            ax.text(-0.5, y, f'q[{i}]', fontsize=12, ha='right', va='center')
            
            # Collect gate positions on this line
            gate_x_positions = []
            for gate_pos in all_gate_positions:
                if gate_pos['type'] == 'single' and gate_pos['y'] == y:
                    gate_x_positions.append(gate_pos['x'])
                elif gate_pos['type'] == 'two':
                    if gate_pos['control_y'] == y or gate_pos['target_y'] == y:
                        gate_x_positions.append(gate_pos['x'])
            
            gate_x_positions = sorted(set(gate_x_positions))
            
            # Draw segmented lines
            current_x = -0.3
            for gate_x in gate_x_positions:
                # Draw line segment before the gate
                if current_x < gate_x - 0.4:
                    ax.plot([current_x, gate_x - 0.4], [y, y], 'k-', linewidth=1.5)
                # Skip gate area
                current_x = gate_x + 0.4
            
            # Draw the last line segment
            if current_x < max_x + 0.5:
                ax.plot([current_x, max_x + 0.5], [y, y], 'k-', linewidth=1.5)
    
    def _draw_single_gate(self, ax, gate, gate_positions, qubit_count):
        """Draw single-qubit gate"""
        qubit = gate['qubits'][0]
        gate_name = gate['gate']
        
        x = gate_positions[qubit]
        y = qubit_count - 1 - qubit
        
        # Draw gate box - increase size, add white border
        color = self.colors.get(gate_name, '#CCCCCC')
        
        # White background for better contrast
        bg_rect = FancyBboxPatch((x - 0.35, y - 0.2), 0.7, 0.4,
                                boxstyle="round,pad=0.03",
                                facecolor='white', edgecolor='black', linewidth=2)
        ax.add_patch(bg_rect)
        
        # Colored gate frame
        gate_rect = FancyBboxPatch((x - 0.32, y - 0.17), 0.64, 0.34,
                                  boxstyle="round,pad=0.02",
                                  facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.add_patch(gate_rect)
        
        # Add gate label - use ASCII compatible characters, increase font size
        if gate_name == 'sdg':
            label = 'S+'  # Use S+ instead of S† to avoid font compatibility issues
        else:
            label = gate_name.upper()
        ax.text(x, y, label, ha='center', va='center', fontsize=14, fontweight='bold', color='black')
        
        # Update position
        gate_positions[qubit] += 1
    
    def _draw_two_gate(self, ax, gate, gate_positions, qubit_count):
        """Draw two-qubit gate"""
        control, target = gate['qubits']
        gate_name = gate['gate']
        
        # Ensure both qubits are in the same column
        max_pos = max(gate_positions[control], gate_positions[target])
        x = max_pos
        
        control_y = qubit_count - 1 - control
        target_y = qubit_count - 1 - target
        
        if gate_name == 'cx':
            # CNOT gate: draw control qubit as dot, target qubit as ⊕
            # Connection line - draw first to avoid being covered by gates, use light gray
            ax.plot([x, x], [min(control_y, target_y), max(control_y, target_y)], 
                   color='gray', linewidth=2.5, alpha=0.6)
            
            # Control qubit - increase size, add white border
            control_bg = Circle((x, control_y), 0.15, facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(control_bg)
            control_circle = Circle((x, control_y), 0.12, facecolor='black', edgecolor='black')
            ax.add_patch(control_circle)
            
            # Target qubit - increase size, clearer ⊕ symbol
            target_bg = Circle((x, target_y), 0.22, facecolor='white', edgecolor='black', linewidth=2)
            ax.add_patch(target_bg)
            target_circle = Circle((x, target_y), 0.18, facecolor='white', 
                                 edgecolor='black', linewidth=2)
            ax.add_patch(target_circle)
            # ⊕ symbol
            ax.plot([x - 0.12, x + 0.12], [target_y, target_y], 'k-', linewidth=3)
            ax.plot([x, x], [target_y - 0.12, target_y + 0.12], 'k-', linewidth=3)
        
        else:  # cz, cy and other two-qubit gates
            # Connection line - use light gray
            ax.plot([x, x], [min(control_y, target_y), max(control_y, target_y)], 
                   color='gray', linewidth=2.5, alpha=0.6)
            
            # Draw both qubits as boxes - increase size, add background
            color = self.colors.get(gate_name, '#CCCCCC')
            
            # Control qubit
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
            
            # Target qubit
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
        
        # Update positions
        gate_positions[control] = x + 1
        gate_positions[target] = x + 1
    
    def _add_legend(self, ax):
        """Add legend"""
        legend_elements = []
        for gate, color in self.colors.items():
            # Use ASCII compatible characters to avoid font issues
            if gate == 'sdg':
                label = 'S+'  # Use S+ instead of S†
            else:
                label = gate.upper()
            legend_elements.append(mpatches.Patch(color=color, label=label))
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))


class DatasetExplorer:
    """Dataset explorer"""
    
    def __init__(self, base_dir: str = "."):
        self.base_dir = base_dir
        self.dataset_dirs = self._find_dataset_directories()
        
    def _find_dataset_directories(self) -> Dict[str, str]:
        """Find all dataset directories"""
        dirs = {}
        
        # Find datasets with different qubit counts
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
                    # Extract qubit count information
                    qubit_match = re.search(r'(\d+)qubit', dir_name)
                    if qubit_match:
                        qubit_num = qubit_match.group(1)
                        key = f"{qubit_num}qubit"
                    else:
                        key = dir_name
                    dirs[key] = dir_path
        
        return dirs
    
    def list_available_datasets(self):
        """List available datasets"""
        print("=== Available Datasets ===")
        for i, (key, path) in enumerate(self.dataset_dirs.items(), 1):
            qasm_files = glob.glob(os.path.join(path, "*.qasm"))
            print(f"{i}. {key}: {len(qasm_files)} circuit files")
            print(f"   Path: {path}")
        print()
    
    def get_qasm_files(self, dataset_key: str) -> List[str]:
        """Get all QASM files for specified dataset"""
        if dataset_key not in self.dataset_dirs:
            return []
        
        dataset_path = self.dataset_dirs[dataset_key]
        return glob.glob(os.path.join(dataset_path, "*.qasm"))


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Universal PQC Circuit Visualizer')
    parser.add_argument('--mode', choices=['specific', 'random'], default='interactive',
                       help='Visualization mode: specific (specify file) or random (random 10 circuits)')
    parser.add_argument('--dataset', type=str, help='Dataset name (e.g., 4qubit, 5qubit)')
    parser.add_argument('--file_number', type=int, help='File number to visualize')
    parser.add_argument('--output_dir', type=str, default='circuit_visualizations',
                       help='Output directory path')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize components
    explorer = DatasetExplorer()
    parser_obj = QASMParser()
    visualizer = CircuitVisualizer()
    
    print("=== Universal PQC Circuit Visualizer ===")
    print("Supports quantum circuit visualization for any number of qubits\n")
    
    # Interactive mode
    if args.mode == 'interactive' or not args.dataset:
        while True:
            explorer.list_available_datasets()
            
            print("Please select operation:")
            print("1. Visualize specified circuit by file number")
            print("2. Randomly visualize 10 circuits")
            print("3. Exit program")
            
            try:
                choice = input("\nPlease enter your choice (1-3): ").strip()
                
                if choice == '3':
                    print("Program exited.")
                    break
                elif choice in ['1', '2']:
                    # Select dataset
                    datasets = list(explorer.dataset_dirs.keys())
                    print(f"\nPlease select dataset (1-{len(datasets)}):")
                    for i, dataset in enumerate(datasets, 1):
                        print(f"{i}. {dataset}")
                    
                    dataset_choice = int(input("Dataset number: ")) - 1
                    if 0 <= dataset_choice < len(datasets):
                        selected_dataset = datasets[dataset_choice]
                        qasm_files = explorer.get_qasm_files(selected_dataset)
                        
                        if not qasm_files:
                            print("No QASM files found in this dataset.")
                            continue
                        
                        if choice == '1':
                            # Specific file visualization
                            print(f"\nDataset {selected_dataset} contains {len(qasm_files)} files")
                            file_num = int(input("Please enter file number (1-{}): ".format(len(qasm_files))))
                            
                            if 1 <= file_num <= len(qasm_files):
                                selected_file = qasm_files[file_num - 1]
                                circuit_info = parser_obj.parse_qasm_file(selected_file)
                                
                                if circuit_info:
                                    output_path = os.path.join(args.output_dir, 
                                                             f"{selected_dataset}_circuit_{file_num}.png")
                                    visualizer.visualize_circuit(circuit_info, output_path)
                            else:
                                print("Invalid file number.")
                        
                        elif choice == '2':
                            # Random visualization of 10 circuits
                            print(f"\nRandomly selecting 10 circuits from dataset {selected_dataset} for visualization...")
                            random_files = random.sample(qasm_files, min(10, len(qasm_files)))
                            
                            for i, file_path in enumerate(random_files, 1):
                                circuit_info = parser_obj.parse_qasm_file(file_path)
                                if circuit_info:
                                    output_path = os.path.join(args.output_dir,
                                                             f"{selected_dataset}_random_{i}.png")
                                    visualizer.visualize_circuit(circuit_info, output_path, show=False)
                            
                            print(f"Complete! Generated {len(random_files)} circuit visualization images.")
                    else:
                        print("Invalid dataset selection.")
                else:
                    print("Invalid selection, please re-enter.")
                    
            except (ValueError, KeyboardInterrupt):
                print("\nProgram interrupted.")
                break
            except Exception as e:
                print(f"Error occurred: {e}")
    
    # Command line mode
    else:
        qasm_files = explorer.get_qasm_files(args.dataset)
        if not qasm_files:
            print(f"Dataset not found: {args.dataset}")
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
