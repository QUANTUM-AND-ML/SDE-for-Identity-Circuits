#!/usr/bin/env python3
"""
Generate 5-Qubit Identity Circuits using Trained Score Network

This script loads the trained 5-qubit score network model and generates identity quantum circuits
in QASM format similar to the original identity circuits.
"""

import torch
import numpy as np
import json
import os
from datetime import datetime
from tqdm import tqdm
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from train_score_network_5qubit import (
    QuantumCircuitScoreNetwork5Qubit,
    NeuralArchitectureDiffusionSDE5Qubit
)
from train_score_network import (
    discretize_quantum_circuits,
    validate_generated_circuits
)

import sys
import os

# Add parent directory to path to import the fix
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fix_sde_identity_generation import circuit_matrix_to_identity_qasm


def load_trained_model(model_path: str = "identity_score_network_5qubit.pth", device: torch.device = None):
    """Load the trained 5-qubit score network model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    # Initialize model with saved configuration for 5-qubit circuits
    model = QuantumCircuitScoreNetwork5Qubit(
        max_depth=100,
        max_qubits=5,  # Changed to 5 qubits
        hidden_dim=192,  # Match training configuration
        num_transformer_blocks=8,  # Match training configuration
        num_attention_heads=8,
        dropout=0.1
    )

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Initialize SDE with saved parameters
    sde_params = checkpoint['sde_params']
    sde = NeuralArchitectureDiffusionSDE5Qubit(
        sigma_min=sde_params['sigma_min'],
        sigma_max=sde_params['sigma_max'],
        T=sde_params['T']
    )

    print(f"Loaded 5-qubit model from epoch {checkpoint['epoch']}")
    print(f"Training loss: {checkpoint['train_loss']:.6f}")
    print(f"Validation loss: {checkpoint['val_loss']:.6f}")

    return model, sde


def sample_from_score_network_5qubit(model: QuantumCircuitScoreNetwork5Qubit, 
                                    sde: NeuralArchitectureDiffusionSDE5Qubit,
                                    batch_size: int = 4,
                                    num_steps: int = 100,
                                    device: torch.device = None) -> torch.Tensor:
    """
    Sample 5-qubit quantum circuits using the trained score network via reverse SDE.
    
    Args:
        model: Trained 5-qubit score network
        sde: 5-qubit SDE object
        batch_size: Number of samples to generate
        num_steps: Number of reverse diffusion steps
        device: Device to run sampling on
        
    Returns:
        Generated circuit matrices [batch_size, 100, 5, 25]
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    # Start from pure noise with correct dimensions for 5-qubit circuits
    # [batch_size, max_depth, max_qubits, max_qubits + features]
    # For 5 qubits: 5 qubits + 20 features = 25 total features
    x = torch.randn(batch_size, 100, 5, 25, device=device)
    
    # Time steps for reverse process
    dt = sde.T / num_steps
    time_steps = torch.linspace(sde.T, 0, num_steps, device=device)
    
    import math
    
    with torch.no_grad():
        for i, t in enumerate(time_steps[:-1]):
            t_batch = torch.full((batch_size,), t, device=device)
            
            # Predict score
            score = model(x, t_batch)
            
            # Reverse SDE step
            drift, diffusion = sde.sde_reverse(x, t_batch, score)
            
            # Euler-Maruyama step
            x = x + drift * dt
            if i < len(time_steps) - 2:  # Don't add noise in the final step
                # Fix broadcasting: diffusion is [batch_size], expand to [batch_size, 1, 1, 1]
                x = x + diffusion[:, None, None, None] * math.sqrt(dt) * torch.randn_like(x)
    
    return x


def is_identity_circuit(qasm_string: str) -> bool:
    """
    检查QASM电路是否实现恒等操作

    Args:
        qasm_string (str): QASM代码字符串

    Returns:
        bool: 如果电路为恒等电路则返回True，否则返回False
    """
    try:
        # 将QASM字符串转换为QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_string)

        # 获取电路的酉矩阵
        unitary = Operator(circuit).data

        # 创建相同大小的单位矩阵
        n_qubits = circuit.num_qubits
        identity = np.eye(2 ** n_qubits, dtype=complex)

        # 检查电路酉矩阵是否接近单位矩阵（在数值精度范围内）
        return np.allclose(unitary, identity, atol=1e-10)

    except Exception as e:
        # 如果解析或计算出错，则认为不是有效的恒等电路
        return False


def circuit_matrix_to_qasm(circuit_matrix: torch.Tensor, circuit_id: int = 0) -> str:
    """
    Convert a discretized 5-qubit circuit matrix back to QASM format.
    """
    max_depth, max_qubits = circuit_matrix.shape[:2]

    # Extract operation part (skip adjacency part)
    op_part = circuit_matrix[:, :, max_qubits:]  # [depth, qubits, features]

    qasm_lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{max_qubits}];"
    ]

    # Gate type mapping (matches the gate types from circuit encoder)
    gate_types = [
        'PauliX', 'PauliY', 'PauliZ', 'Hadamard', 'RX', 'RY', 'RZ',
        'CNOT', 'CZ', 'U3', 'SWAP', 'S', 'Sdg', 'START', 'END'
    ]

    # QASM gate mapping
    qasm_gates = {
        'PauliX': 'x', 'PauliY': 'y', 'PauliZ': 'z', 'Hadamard': 'h',
        'S': 's', 'Sdg': 'sdg', 'CNOT': 'cx'
    }

    added_gates = 0
    max_gates = 60  # Increased limit for 5-qubit circuits

    for depth in range(max_depth):
        if added_gates >= max_gates:
            break

        for qubit in range(max_qubits):
            if added_gates >= max_gates:
                break

            # Get gate type probabilities for this position
            gate_probs = op_part[depth, qubit, :15]  # First 15 features are gate types
            qubit_involvement = op_part[depth, qubit, 15:]  # Last features are qubit involvement

            # Find dominant gate type
            dominant_gate_idx = torch.argmax(gate_probs).item()
            gate_confidence = gate_probs[dominant_gate_idx].item()

            # Only add gates with reasonable confidence and qubit involvement
            if gate_confidence > 0.1 and torch.max(torch.abs(qubit_involvement)).item() > 0.05:
                gate_name = gate_types[dominant_gate_idx]

                # Skip START/END tokens
                if gate_name in ['START', 'END']:
                    continue

                # Convert to QASM
                if gate_name in qasm_gates:
                    qasm_gate = qasm_gates[gate_name]

                    if gate_name == 'CNOT':
                        # Two-qubit gate: choose target qubit
                        possible_targets = [q for q in range(max_qubits) if q != qubit]
                        if possible_targets:
                            target = np.random.choice(possible_targets)
                            qasm_lines.append(f"{qasm_gate} q[{qubit}],q[{target}];")
                            added_gates += 1
                    else:
                        # Single-qubit gate
                        qasm_lines.append(f"{qasm_gate} q[{qubit}];")
                        added_gates += 1

    # If no gates were added, add some basic identity-preserving gates for 5 qubits
    if added_gates == 0:
        # Add some basic gates that can form identity operations
        qasm_lines.extend([
            "h q[0];",
            "h q[0];",  # H H = I
            "s q[1];",
            "sdg q[1];",  # S S† = I
            "x q[2];",
            "x q[2];",  # X X = I
            "y q[3];",
            "y q[3];",  # Y Y = I
            "z q[4];",
            "z q[4];",  # Z Z = I
        ])

    return "\n".join(qasm_lines)


def generate_verified_identity_circuits(target_valid_circuits: int = 10,
                                        output_dir: str = "verified_identity_qasm_5qubit",
                                        target_two_qubit_gates: int = None,
                                        model_path: str = "identity_score_network_5qubit.pth",
                                        max_attempts: int = None):
    """
    Generate and verify 5-qubit identity quantum circuits, only saving verified identity circuits

    Args:
        target_valid_circuits: Target number of valid identity circuits
        output_dir: Output directory
        target_two_qubit_gates: Target number of two-qubit gates
        model_path: Model file path
        max_attempts: Maximum attempts (default: 15x target circuits)
    """
    if max_attempts is None:
        max_attempts = target_valid_circuits * 15  # Based on ~7% success rate estimation

    print(f"Target: Generate {target_valid_circuits} valid 5-qubit identity circuits")
    print(f"Maximum attempts: {max_attempts}")
    if target_two_qubit_gates is not None:
        print(f"Target two-qubit gates: {target_two_qubit_gates}")
    else:
        print("Using SDE complexity guidance")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load trained model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model, sde = load_trained_model(model_path=model_path, device=device)

    # 统计变量
    valid_circuits = []
    total_attempts = 0
    valid_count = 0
    batch_size = 4

    # 创建进度条
    pbar = tqdm(total=target_valid_circuits, desc="生成5量子比特有效电路")
    pbar.set_postfix({'attempts': 0, 'rate': 0.0})

    while valid_count < target_valid_circuits and total_attempts < max_attempts:
        # 计算当前批次大小
        remaining_needed = target_valid_circuits - valid_count
        current_batch_size = min(batch_size, remaining_needed * 3, max_attempts - total_attempts)

        if current_batch_size <= 0:
            break

        # 从训练模型中采样
        circuits = sample_from_score_network_5qubit(
            model=model,
            sde=sde,
            batch_size=current_batch_size,
            num_steps=50,
            device=device
        )

        # 离散化电路
        discrete_circuits = discretize_quantum_circuits(circuits)

        # 处理每个生成的电路
        for i, circuit in enumerate(discrete_circuits):
            if valid_count >= target_valid_circuits or total_attempts >= max_attempts:
                break

            total_attempts += 1

            # 使用修复的恒等生成函数
            qasm_content = circuit_matrix_to_identity_qasm(
                circuit,
                circuit_id=total_attempts,
                target_two_qubit_gates=target_two_qubit_gates
            )

            # 验证是否为恒等电路
            if is_identity_circuit(qasm_content):
                valid_count += 1

                # 保存有效的电路
                filename = f"identity_5qubit_{valid_count:04d}.qasm"
                filepath = os.path.join(output_dir, filename)

                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(qasm_content)

                valid_circuits.append({
                    'filename': filename,
                    'filepath': filepath,
                    'attempt_number': total_attempts,
                    'circuit_id': valid_count
                })

                # 更新进度条
                success_rate = (valid_count / total_attempts * 100) if total_attempts > 0 else 0
                pbar.set_postfix({'attempts': total_attempts, 'rate': success_rate})
                pbar.update(1)

    pbar.close()

    # 计算最终统计
    success_rate = (valid_count / total_attempts * 100) if total_attempts > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"5量子比特电路生成完成！")
    print(f"目标电路数: {target_valid_circuits}")
    print(f"实际生成数: {valid_count}")
    print(f"总尝试次数: {total_attempts}")
    print(f"成功率: {success_rate:.2f}%")
    print(f"文件保存在: {output_dir}/")
    print(f"{'=' * 60}")

    # 生成详细报告
    generation_report = {
        'generation_timestamp': datetime.now().isoformat(),
        'target_valid_circuits': target_valid_circuits,
        'actual_generated_circuits': valid_count,
        'total_attempts': total_attempts,
        'success_rate_percent': round(success_rate, 2),
        'max_attempts': max_attempts,
        'output_directory': output_dir,
        'model_path': model_path,
        'model_info': {
            'max_depth': 100,
            'max_qubits': 5,
            'hidden_dim': 192
        },
        'generation_settings': {
            'target_two_qubit_gates': target_two_qubit_gates,
            'batch_size': batch_size,
            'device': str(device)
        },
        'generated_circuits': valid_circuits
    }

    # 保存生成报告
    report_path = os.path.join(output_dir, 'generation_report_5qubit.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(generation_report, f, indent=2, ensure_ascii=False)

    print(f"详细报告保存到: {report_path}")

    return [circuit['filepath'] for circuit in valid_circuits]


if __name__ == "__main__":
    """
    5量子比特恒等量子电路生成器

    简单运行: python generate_identity_circuits_5qubit.py
    然后在命令行输入您想要的恒等PQC数目即可
    """

    try:
        print("=" * 70)
        print("🔬 5量子比特恒等量子PQC电路生成器")
        print("=" * 70)
        print("✨ 本工具将生成并验证5量子比特恒等量子电路，只保存验证正确的PQC")
        print("📍 文件将保存到: filtered_identity_results_5qubit/successful_identity_circuits/")
        print("🎯 每个电路包含适当数量的双量子门")
        print("-" * 70)

        # 交互式获取用户输入
        while True:
            try:
                user_input = input("\n🔢 请输入您想要生成的5量子比特恒等PQC数目: ").strip()

                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("👋 退出程序")
                    exit(0)

                target_circuits = int(user_input)

                if target_circuits <= 0:
                    print("❌ 请输入一个大于0的正整数")
                    continue
                elif target_circuits > 10000:
                    confirm = input(f"⚠️  您要生成{target_circuits}个电路，这可能需要很长时间。确认吗？(y/n): ")
                    if confirm.lower() not in ['y', 'yes', '是']:
                        continue

                break

            except ValueError:
                print("❌ 请输入一个有效的数字")
            except KeyboardInterrupt:
                print("\n👋 用户取消，退出程序")
                exit(0)

        # 估算时间和尝试次数
        estimated_attempts = target_circuits * 4  # 基于25%成功率估算
        print(f"\n📊 预估信息:")
        print(f"   目标电路数: {target_circuits}")
        print(f"   预计尝试次数: ~{estimated_attempts:,}")
        print(f"   预估成功率: ~25%")

        # 最终确认
        confirm_start = input(f"\n🚀 开始生成？(按Enter确认，或输入n取消): ").strip()
        if confirm_start.lower() in ['n', 'no', 'cancel', '取消']:
            print("👋 已取消")
            exit(0)

        print("\n" + "=" * 70)
        print("🚀 开始生成并验证5量子比特恒等量子电路...")
        print("=" * 70)

        # 动态构建模型文件的绝对路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "identity_score_network_5qubit.pth")

        # 运行生成程序
        qasm_files = generate_verified_identity_circuits(
            target_valid_circuits=target_circuits,
            output_dir="filtered_identity_results_5qubit/successful_identity_circuits",
            target_two_qubit_gates=6,  # 适合5量子比特的双门数量
            model_path=model_path,
            max_attempts=None  # 自动计算
        )

        # 显示结果
        print(f"\n🎉 任务完成！")
        print("=" * 70)
        print(f"✅ 成功生成 {len(qasm_files)} 个验证正确的5量子比特恒等PQC电路")
        print(f"📁 文件保存位置: filtered_identity_results_5qubit/successful_identity_circuits/")

        if len(qasm_files) > 0:
            print(f"\n📋 生成的文件样例:")
            for i, filepath in enumerate(qasm_files[:5], 1):  # 显示前5个文件
                print(f"   {i}. {os.path.basename(filepath)}")
            if len(qasm_files) > 5:
                print(f"   ... 以及其他 {len(qasm_files) - 5} 个文件")

            print(f"\n📈 详细报告已保存到:")
            print(f"   filtered_identity_results_5qubit/successful_identity_circuits/generation_report_5qubit.json")

        print("=" * 70)
        print("🎊 恭喜！所有5量子比特恒等PQC电路已成功生成完成！")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n\n⏹️  用户中断，程序已停止")
        exit(0)
    except Exception as e:
        print(f"\n❌ 程序执行出错: {e}")
        import traceback

        print("\n📝 详细错误信息:")
        traceback.print_exc()
        print("\n💡 请检查5量子比特模型文件路径和依赖库是否正确安装")
