#!/usr/bin/env python3
"""
generate_5qubit_identity_dataset.py

Generate large number of 5-qubit identity circuits (complex circuit construction but overall equals I),
and export each circuit as a .qasm file.
"""

import os
import random
from datetime import datetime
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import math
from qiskit.qasm2 import dumps
from tqdm import tqdm  # 可选，方便显示进度。pip install tqdm if needed
import numpy as np

# -------- User configurable section --------
NUM_CIRCUITS = 30000         # Number of circuits to generate (5-qubit: 30k data points)
NUM_QUBITS = 5              # Fixed 5 qubits
OUT_DIR = "identity_qasm_5"   # Output directory (will be created automatically)
RANDOM_SEED = 2025          # Random seed (changeable)
MIN_BLOCKS = 5              # Minimum number of "construction blocks" per circuit (5-qubit increased complexity)
MAX_BLOCKS = 15             # Maximum number of "construction blocks" per circuit (5-qubit increased complexity)
VERIFY_FIRST_K = 200        # Whether to verify first K circuits for identity operator (0 = no verification)
# --------------------------------

random.seed(RANDOM_SEED)

# Create output directory if it doesn't exist
os.makedirs(OUT_DIR, exist_ok=True)

# If tqdm is not available, comment out tqdm and use range()
use_tqdm = True
try:
    _ = tqdm([1])
except Exception:
    use_tqdm = False

# ---- 5-qubit specialized construction rule function collection ----
def add_pair_U_Udg(qc: QuantumCircuit, qubits, rng):
    r"""Randomly select a single-qubit gate U, then add U; U^\dagger"""
    q = rng.choice(qubits)
    g = rng.choice(["h", "s", "x", "y", "z", "t"])  # Add T gate
    if g == "h":
        qc.h(q); qc.h(q)  # H is self-inverse
    elif g == "s":
        qc.s(q); qc.sdg(q)
    elif g == "t":
        qc.t(q); qc.tdg(q)  # T gate and its conjugate
    elif g == "x":
        qc.x(q); qc.x(q)
    elif g == "y":
        qc.y(q); qc.y(q)
    elif g == "z":
        qc.z(q); qc.z(q)

def add_double_cx(qc: QuantumCircuit, qubits, rng):
    """CX(ctrl,tgt); CX(ctrl,tgt) -> identity"""
    a, b = rng.sample(qubits, 2)
    qc.cx(a, b); qc.cx(a, b)

def add_double_cz(qc: QuantumCircuit, qubits, rng):
    """CZ(ctrl,tgt); CZ(ctrl,tgt) -> identity (5比特新增)"""
    a, b = rng.sample(qubits, 2)
    qc.cz(a, b); qc.cz(a, b)

def add_swap_via_cx_pair(qc: QuantumCircuit, qubits, rng):
    """Add SWAP (3 CX), then do inverse SWAP to cancel (total identity)"""
    a, b = rng.sample(qubits, 2)
    # SWAP = CX a->b; CX b->a; CX a->b
    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)
    # append inverse of same SWAP -> same sequence in reverse
    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)

def add_5qubit_chain_pattern(qc: QuantumCircuit, qubits, rng):
    """5比特链式模式：创建链式CX然后反向取消"""
    chain = rng.sample(qubits, 5)  # 使用所有5个比特
    # 前向链
    for i in range(4):
        qc.cx(chain[i], chain[i+1])
    # 反向链（取消）
    for i in reversed(range(4)):
        qc.cx(chain[i], chain[i+1])

def add_star_pattern(qc: QuantumCircuit, qubits, rng):
    """星形模式：一个中心比特连接其他所有比特"""
    center = rng.choice(qubits)
    others = [q for q in qubits if q != center]
    # 前向
    for target in others:
        qc.cx(center, target)
    # 反向（取消）
    for target in reversed(others):
        qc.cx(center, target)

def add_conjugation_identity(qc: QuantumCircuit, qubits, rng):
    r"""
    Add gates that commute, so they can be reordered to cancel: A B A^\dagger B^\dagger = A A^\dagger B B^\dagger = I.
    """
    # 5比特系统：使用更多组合
    selected = rng.sample(qubits, min(3, len(qubits)))  # 选择3个比特
    for q in selected:
        qc.z(q)  # Z门（自逆）
    for q in reversed(selected):
        qc.z(q)  # 取消

def add_block_plus_inverse(qc: QuantumCircuit, qubits, rng, block_len=None):
    """
    生成一段随机 Clifford 块，然后附上该块的逆序，保证整体为 I。
    5比特版本：更大的块长度
    """
    if block_len is None:
        block_len = rng.randint(3, 10)  # 5比特增加块长度
    sub = QuantumCircuit(len(qubits))
    for _ in range(block_len):
        typ = rng.choice(["single", "cx", "cz"])  # 增加CZ门
        if typ == "single":
            q = rng.choice(range(len(qubits)))
            g = rng.choice(["h", "s", "t", "x", "y", "z"])  # 增加T门
            if g == "h": sub.h(q)
            elif g == "s": sub.s(q)
            elif g == "t": sub.t(q)
            elif g == "x": sub.x(q)
            elif g == "y": sub.y(q)
            elif g == "z": sub.z(q)
        elif typ == "cx":
            a, b = rng.sample(range(len(qubits)), 2)
            sub.cx(a, b)
        else:  # cz
            a, b = rng.sample(range(len(qubits)), 2)
            sub.cz(a, b)
    # append block then inverse
    qc.compose(sub, inplace=True)
    qc.compose(sub.inverse(), inplace=True)

def add_commuting_pair(qc: QuantumCircuit, qubits, rng):
    r"""
    Add two gates that commute, then their inverses in swapped order
    """
    # 5比特：更复杂的组合
    selected = rng.sample(qubits, min(2, len(qubits)))
    for q in selected:
        qc.z(q)
    for q in reversed(selected):
        qc.z(q)

def add_swap_cancel_pattern(qc: QuantumCircuit, qubits, rng):
    """
    5比特交换取消模式：更复杂的交换网络
    """
    order = rng.sample(qubits, len(qubits))
    # 前向CX链
    for i in range(len(order)-1):
        qc.cx(order[i], order[i+1])
    # 反向CX链（取消）
    for i in reversed(range(len(order)-1)):
        qc.cx(order[i], order[i+1])

def add_controlled_rotation_cancel(qc: QuantumCircuit, qubits, rng):
    """5比特专用：控制旋转门的取消"""
    if len(qubits) >= 2:
        ctrl, target = rng.sample(qubits, 2)
        # 控制旋转门配对
        angle = rng.uniform(0, 2*math.pi)
        qc.cry(angle, ctrl, target)
        qc.cry(-angle, ctrl, target)  # 取消旋转

def add_multi_control_pattern(qc: QuantumCircuit, qubits, rng):
    """5比特：多控制门模式"""
    if len(qubits) >= 3:
        controls = rng.sample(qubits, 2)  # 2个控制比特
        targets = [q for q in qubits if q not in controls]
        target = rng.choice(targets)
        
        # 多控制X门及其取消（通过重复应用）
        # 注意：这里用简化的方法，实际的多控制门需要更复杂的分解
        for ctrl in controls:
            qc.cx(ctrl, target)
        for ctrl in reversed(controls):
            qc.cx(ctrl, target)

# 5比特规则列表（增加新规则）
RULES_5QUBIT = [
    add_pair_U_Udg,
    add_double_cx,
    add_double_cz,  # 新增
    add_swap_via_cx_pair,
    add_5qubit_chain_pattern,  # 新增
    add_star_pattern,  # 新增
    add_conjugation_identity,
    add_block_plus_inverse,
    add_commuting_pair,
    add_swap_cancel_pattern,
    add_controlled_rotation_cancel,  # 新增
    add_multi_control_pattern,  # 新增
]

# ---- 生成函数 ----
def make_5qubit_identity_circuit(num_qubits=5, min_blocks=5, max_blocks=15, rng=None):
    if rng is None:
        rng = random
    qc = QuantumCircuit(num_qubits)
    qubits = list(range(num_qubits))
    n_blocks = rng.randint(min_blocks, max_blocks)
    for _ in range(n_blocks):
        rule = rng.choice(RULES_5QUBIT)
        try:
            rule(qc, qubits, rng)
        except Exception as e:
            # 如果某个规则失败，用简单的规则替代
            add_pair_U_Udg(qc, qubits, rng)
    return qc

# ---- 验证工具 ----
def is_identity_up_to_global_phase(qc: QuantumCircuit, atol=1e-8):
    """用 Operator 比较 qc 是否等于单位矩阵（允许全局相位）。"""
    try:
        op = Operator(qc).data  # 32x32 matrix for 5 qubits
    except Exception as e:
        print(f"Operator 计算失败：{e}")
        return False
    dim = op.shape[0]
    I = np.eye(dim, dtype=complex)  # identity matrix
    
    # Check if op is identity up to global phase
    off_diag_mask = ~np.eye(dim, dtype=bool)
    off_diag_max = np.abs(op[off_diag_mask]).max()
    if off_diag_max > atol:
        return False
    
    # Check diagonal elements have same phase
    diag_elements = np.diag(op)
    
    # All diagonal elements should have same magnitude (should be 1 for unitary)
    diag_mags = np.abs(diag_elements)
    if not np.allclose(diag_mags, 1.0, atol=atol):
        return False
    
    # Check all phases are the same
    if abs(diag_elements[0]) < 1e-12:
        return False
    
    normalized = diag_elements / diag_elements[0]
    if not np.allclose(normalized, 1.0, atol=1e-6):
        return False
        
    return True

# ---- Main generation process ----
def main():
    rng = random.Random(RANDOM_SEED)
    total = NUM_CIRCUITS

    print(f"Starting generation of {total} 5-qubit identity circuits (.qasm) to directory: {OUT_DIR}")
    start_time = datetime.now()

    iterator = range(total)
    if use_tqdm:
        iterator = tqdm(iterator, desc="Generating 5-qubit circuits")

    verified_ok = 0
    for i in iterator:
        qc = make_5qubit_identity_circuit(
            num_qubits=NUM_QUBITS, 
            min_blocks=MIN_BLOCKS, 
            max_blocks=MAX_BLOCKS, 
            rng=rng
        )

        # Filename includes qubit count information
        fname = os.path.join(OUT_DIR, f"circuit_5qubit_{i+1:05d}.qasm")
        # Export QASM string and write file
        qasm_str = dumps(qc)
        with open(fname, "w") as f:
            f.write(qasm_str)

        # Verify first VERIFY_FIRST_K circuits
        if (i < VERIFY_FIRST_K) and VERIFY_FIRST_K > 0:
            ok = is_identity_up_to_global_phase(qc)
            if not ok:
                print(f"Warning: {i+1}th 5-qubit circuit verification failed (non-Identity). Saved as {fname}")
            else:
                verified_ok += 1

    end_time = datetime.now()
    print(f"5-qubit dataset generation complete, time elapsed: {end_time - start_time}")
    if VERIFY_FIRST_K > 0:
        print(f"Verified first {VERIFY_FIRST_K} circuits, {verified_ok}/{VERIFY_FIRST_K} passed verification")
    
    print(f"✅ Successfully generated {total} 5-qubit identity circuits")
    print(f"📁 Files saved in: {OUT_DIR}/")
    print(f"📄 File naming format: circuit_5qubit_XXXXX.qasm")

if __name__ == "__main__":
    main()
