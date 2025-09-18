#!/usr/bin/env python3
"""
generate_6qubit_identity_dataset.py

Generate large number of 6-qubit identity circuits (complex circuit construction but overall equals I),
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
NUM_CIRCUITS = 60000         # Number of circuits to generate (6-qubit: 60k data points)
NUM_QUBITS = 6              # Fixed 6 qubits
OUT_DIR = "identity_qasm_6"   # Output directory (will be created automatically)
RANDOM_SEED = 2025          # Random seed (changeable)
MIN_BLOCKS = 6              # Minimum number of "construction blocks" per circuit (6-qubit increased complexity)
MAX_BLOCKS = 20             # Maximum number of "construction blocks" per circuit (6-qubit significantly increased complexity)
VERIFY_FIRST_K = 300        # Whether to verify first K circuits for identity operator (0 = no verification)
# --------------------------------

random.seed(RANDOM_SEED)

# 若输出目录不存在则创建
os.makedirs(OUT_DIR, exist_ok=True)

# 若 tqdm 不可用，注释 out tqdm 用 range()
use_tqdm = True
try:
    _ = tqdm([1])
except Exception:
    use_tqdm = False

# ---- 6比特专用构造规则函数集合 ----
def add_pair_U_Udg(qc: QuantumCircuit, qubits, rng):
    r"""随机选择一个单比特门 U，然后添加 U; U^\dagger"""
    q = rng.choice(qubits)
    g = rng.choice(["h", "s", "x", "y", "z", "t", "sx"])  # 增加SX门
    if g == "h":
        qc.h(q); qc.h(q)  # H is self-inverse
    elif g == "s":
        qc.s(q); qc.sdg(q)
    elif g == "t":
        qc.t(q); qc.tdg(q)  # T门及其共轭
    elif g == "sx":
        qc.sx(q); qc.sxdg(q)  # SX门及其共轭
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
    """CZ(ctrl,tgt); CZ(ctrl,tgt) -> identity"""
    a, b = rng.sample(qubits, 2)
    qc.cz(a, b); qc.cz(a, b)

def add_triple_swap(qc: QuantumCircuit, qubits, rng):
    """三重交换模式（6比特专用）"""
    if len(qubits) >= 3:
        a, b, c = rng.sample(qubits, 3)
        # SWAP a-b, SWAP b-c, SWAP a-c, then reverse
        qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)  # SWAP a-b
        qc.cx(b, c); qc.cx(c, b); qc.cx(b, c)  # SWAP b-c
        qc.cx(a, c); qc.cx(c, a); qc.cx(a, c)  # SWAP a-c
        # Reverse to cancel
        qc.cx(a, c); qc.cx(c, a); qc.cx(a, c)  # SWAP a-c
        qc.cx(b, c); qc.cx(c, b); qc.cx(b, c)  # SWAP b-c
        qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)  # SWAP a-b

def add_6qubit_chain_pattern(qc: QuantumCircuit, qubits, rng):
    """6比特链式模式：创建长链CX然后反向取消"""
    chain = rng.sample(qubits, 6)  # 使用所有6个比特
    # 前向链
    for i in range(5):
        qc.cx(chain[i], chain[i+1])
    # 反向链（取消）
    for i in reversed(range(5)):
        qc.cx(chain[i], chain[i+1])

def add_double_star_pattern(qc: QuantumCircuit, qubits, rng):
    """双星形模式：两个中心比特连接其他比特"""
    centers = rng.sample(qubits, 2)
    others = [q for q in qubits if q not in centers]
    
    # 第一个星形
    for target in others[:2]:  # 前两个比特连接第一个中心
        qc.cx(centers[0], target)
    # 第二个星形
    for target in others[2:]:  # 后两个比特连接第二个中心
        qc.cx(centers[1], target)
    
    # 反向取消
    for target in reversed(others[2:]):
        qc.cx(centers[1], target)
    for target in reversed(others[:2]):
        qc.cx(centers[0], target)

def add_ring_pattern(qc: QuantumCircuit, qubits, rng):
    """环形模式：形成环形连接然后取消"""
    ring = rng.sample(qubits, 6)
    # 前向环
    for i in range(6):
        qc.cx(ring[i], ring[(i+1) % 6])
    # 反向环（取消）
    for i in reversed(range(6)):
        qc.cx(ring[i], ring[(i+1) % 6])

def add_pyramid_pattern(qc: QuantumCircuit, qubits, rng):
    """金字塔模式：分层连接"""
    pyramid = rng.sample(qubits, 6)
    # 第一层：底层三个比特
    base = pyramid[:3]
    for i in range(2):
        qc.cx(base[i], base[i+1])
    
    # 第二层：中层两个比特
    mid = pyramid[3:5]
    for b in base:
        for m in mid:
            qc.cx(b, m)
    
    # 第三层：顶层一个比特
    top = pyramid[5]
    for m in mid:
        qc.cx(m, top)
    
    # 反向取消
    for m in reversed(mid):
        qc.cx(m, top)
    for b in reversed(base):
        for m in reversed(mid):
            qc.cx(b, m)
    for i in reversed(range(2)):
        qc.cx(base[i], base[i+1])

def add_complex_conjugation(qc: QuantumCircuit, qubits, rng):
    """复杂共轭模式：多比特组合"""
    selected = rng.sample(qubits, min(4, len(qubits)))  # 选择4个比特
    # 应用一系列Z门
    for q in selected:
        qc.z(q)
    # 反向应用（Z门自逆）
    for q in reversed(selected):
        qc.z(q)

def add_extended_block_plus_inverse(qc: QuantumCircuit, qubits, rng, block_len=None):
    """
    扩展的块加逆模式：6比特版本更复杂
    """
    if block_len is None:
        block_len = rng.randint(4, 12)  # 6比特增加更大的块长度
    sub = QuantumCircuit(len(qubits))
    for _ in range(block_len):
        typ = rng.choice(["single", "cx", "cz", "cy"])  # 增加CY门
        if typ == "single":
            q = rng.choice(range(len(qubits)))
            g = rng.choice(["h", "s", "t", "sx", "x", "y", "z"])  # 更多单比特门
            if g == "h": sub.h(q)
            elif g == "s": sub.s(q)
            elif g == "t": sub.t(q)
            elif g == "sx": sub.sx(q)
            elif g == "x": sub.x(q)
            elif g == "y": sub.y(q)
            elif g == "z": sub.z(q)
        elif typ == "cx":
            a, b = rng.sample(range(len(qubits)), 2)
            sub.cx(a, b)
        elif typ == "cz":
            a, b = rng.sample(range(len(qubits)), 2)
            sub.cz(a, b)
        else:  # cy
            a, b = rng.sample(range(len(qubits)), 2)
            sub.cy(a, b)
    # append block then inverse
    qc.compose(sub, inplace=True)
    qc.compose(sub.inverse(), inplace=True)

def add_multi_controlled_operations(qc: QuantumCircuit, qubits, rng):
    """多控制操作模式（6比特专用）"""
    if len(qubits) >= 4:
        # 选择控制比特和目标比特
        controls = rng.sample(qubits, 2)  # 2个控制比特
        targets = [q for q in qubits if q not in controls]
        target_pairs = rng.sample(targets, min(2, len(targets)))
        
        # 多控制操作及其取消
        for target in target_pairs:
            for ctrl in controls:
                qc.cx(ctrl, target)
        # 反向取消
        for target in reversed(target_pairs):
            for ctrl in reversed(controls):
                qc.cx(ctrl, target)

def add_6qubit_entangling_pattern(qc: QuantumCircuit, qubits, rng):
    """6比特纠缠模式：复杂的纠缠网络"""
    # 创建复杂的纠缠结构然后取消
    pairs = [(qubits[i], qubits[(i+1) % len(qubits)]) for i in range(len(qubits))]
    
    # 前向纠缠
    for a, b in pairs:
        qc.h(a)
        qc.cx(a, b)
    
    # 反向取消
    for a, b in reversed(pairs):
        qc.cx(a, b)
        qc.h(a)

def add_rotation_cascade(qc: QuantumCircuit, qubits, rng):
    """旋转级联模式"""
    angles = [rng.uniform(0, 2*math.pi) for _ in range(len(qubits)-1)]
    
    # 前向旋转级联
    for i, angle in enumerate(angles):
        if i < len(qubits) - 1:
            qc.cry(angle, qubits[i], qubits[i+1])
    
    # 反向取消
    for i, angle in reversed(list(enumerate(angles))):
        if i < len(qubits) - 1:
            qc.cry(-angle, qubits[i], qubits[i+1])

# 6比特规则列表（大幅扩展）
RULES_6QUBIT = [
    add_pair_U_Udg,
    add_double_cx,
    add_double_cz,
    add_triple_swap,  # 新增
    add_6qubit_chain_pattern,  # 新增
    add_double_star_pattern,  # 新增
    add_ring_pattern,  # 新增
    add_pyramid_pattern,  # 新增
    add_complex_conjugation,
    add_extended_block_plus_inverse,
    add_multi_controlled_operations,  # 新增
    add_6qubit_entangling_pattern,  # 新增
    add_rotation_cascade,  # 新增
]

# ---- 生成函数 ----
def make_6qubit_identity_circuit(num_qubits=6, min_blocks=6, max_blocks=20, rng=None):
    if rng is None:
        rng = random
    qc = QuantumCircuit(num_qubits)
    qubits = list(range(num_qubits))
    n_blocks = rng.randint(min_blocks, max_blocks)
    for _ in range(n_blocks):
        rule = rng.choice(RULES_6QUBIT)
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
        op = Operator(qc).data  # 64x64 matrix for 6 qubits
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

    print(f"Starting generation of {total} 6-qubit identity circuits (.qasm) to directory: {OUT_DIR}")
    print(f"⚠️  Note: 6-qubit dataset generation may take considerable time...")
    start_time = datetime.now()

    iterator = range(total)
    if use_tqdm:
        iterator = tqdm(iterator, desc="Generating 6-qubit circuits")

    verified_ok = 0
    for i in iterator:
        qc = make_6qubit_identity_circuit(
            num_qubits=NUM_QUBITS, 
            min_blocks=MIN_BLOCKS, 
            max_blocks=MAX_BLOCKS, 
            rng=rng
        )

        # Filename includes qubit count information
        fname = os.path.join(OUT_DIR, f"circuit_6qubit_{i+1:05d}.qasm")
        # Export QASM string and write file
        qasm_str = dumps(qc)
        with open(fname, "w") as f:
            f.write(qasm_str)

        # Verify first VERIFY_FIRST_K circuits
        if (i < VERIFY_FIRST_K) and VERIFY_FIRST_K > 0:
            ok = is_identity_up_to_global_phase(qc)
            if not ok:
                print(f"Warning: {i+1}th 6-qubit circuit verification failed (non-Identity). Saved as {fname}")
            else:
                verified_ok += 1

        # Show progress every 10000 circuits
        if (i + 1) % 10000 == 0 and not use_tqdm:
            elapsed = datetime.now() - start_time
            print(f"Generated {i+1}/{total} circuits, time elapsed: {elapsed}")

    end_time = datetime.now()
    print(f"6-qubit dataset generation complete, total time elapsed: {end_time - start_time}")
    if VERIFY_FIRST_K > 0:
        print(f"Verified first {VERIFY_FIRST_K} circuits, {verified_ok}/{VERIFY_FIRST_K} passed verification")
    
    print(f"✅ Successfully generated {total} 6-qubit identity circuits")
    print(f"📁 Files saved in: {OUT_DIR}/")
    print(f"📄 File naming format: circuit_6qubit_XXXXX.qasm")
    
    # Calculate dataset size estimation
    avg_file_size = 500  # Estimated average file size (bytes)
    total_size_mb = (total * avg_file_size) / (1024 * 1024)
    print(f"📊 Estimated dataset size: ~{total_size_mb:.1f} MB")

if __name__ == "__main__":
    main()
