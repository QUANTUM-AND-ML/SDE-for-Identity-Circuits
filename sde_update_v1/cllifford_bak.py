#!/usr/bin/env python3
"""
gen_identity_qasm.py

生成大量 4-qubit 恒等电路（电路构造复杂但总体等于 I），并将每个电路导出为 .qasm 文件。
"""

import os
import random
from datetime import datetime
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import math
from qiskit.qasm2 import dumps
from tqdm import tqdm  # 可选，方便显示进度。pip install tqdm if needed

# -------- 用户可配置部分 --------
NUM_CIRCUITS = 10000      # 要生成的电路数量（用户要求：10000）
NUM_QUBITS = 4              # 固定 4 qubit
OUT_DIR = "identity_qasm"   # 输出目录（会自动创建）
RANDOM_SEED = 2025          # 随机种子（可改）
MIN_BLOCKS = 4              # 每条电路至少包含多少“构造块”
MAX_BLOCKS = 12             # 每条电路最多包含多少“构造块”
VERIFY_FIRST_K = 100         # 是否验证前 K 个电路的算子是否为单位矩阵（0 = 不验证）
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

# ---- 构造规则函数集合 ----
def add_pair_U_Udg(qc: QuantumCircuit, qubits, rng):
    r"""随机选择一个单比特门 U，然后添加 U; U^\dagger"""
    q = rng.choice(qubits)
    g = rng.choice(["h", "s", "x", "y", "z"])
    if g == "h":
        qc.h(q); qc.h(q)  # H is self-inverse
    elif g == "s":
        qc.s(q); qc.sdg(q)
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

def add_swap_via_cx_pair(qc: QuantumCircuit, qubits, rng):
    """Add SWAP (3 CX), then do inverse SWAP to cancel (total identity)"""
    a, b = rng.sample(qubits, 2)
    # SWAP = CX a->b; CX b->a; CX a->b
    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)
    # append inverse of same SWAP -> same sequence in reverse (but SWAP is self-inverse,
    # so adding the same again would yield identity for the pair)
    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)

def add_conjugation_identity(qc: QuantumCircuit, qubits, rng):
    r"""
    Add gates that commute, so they can be reordered to cancel: A B A^\dagger B^\dagger = A A^\dagger B B^\dagger = I.
    This only works if [A,B] = 0 (A and B commute).
    """
    # Use gates that commute: Z gates on different qubits always commute
    q1 = rng.choice(qubits)
    q2 = rng.choice([q for q in qubits if q != q1])  # ensure different qubits
    
    # Apply commuting gates: Z(q1) Z(q2) Z(q1)† Z(q2)† = Z(q1) Z(q2) Z(q1) Z(q2) = I
    qc.z(q1)    # A
    qc.z(q2)    # B  
    qc.z(q1)    # A† (Z is self-inverse)
    qc.z(q2)    # B† (Z is self-inverse)

def add_block_plus_inverse(qc: QuantumCircuit, qubits, rng, block_len=None):
    """
    生成一段随机 Clifford 块 (只包含 H, S, CX)，然后附上该块的逆序，保证整体为 I。
    block_len 可选：块内门数。
    """
    if block_len is None:
        block_len = rng.randint(2, 8)
    sub = QuantumCircuit(len(qubits))
    for _ in range(block_len):
        typ = rng.choice(["single", "cx"])
        if typ == "single":
            q = rng.choice(range(len(qubits)))  # use 0-indexed qubits for sub-circuit
            g = rng.choice(["h", "s", "x", "y", "z"])
            if g == "h": sub.h(q)
            elif g == "s": sub.s(q)
            elif g == "x": sub.x(q)
            elif g == "y": sub.y(q)
            elif g == "z": sub.z(q)
        else:
            a, b = rng.sample(range(len(qubits)), 2)  # use 0-indexed qubits for sub-circuit
            sub.cx(a, b)
    # append block then inverse
    qc.compose(sub, inplace=True)
    # inverse: use QuantumCircuit.inverse()
    qc.compose(sub.inverse(), inplace=True)

def add_commuting_pair(qc: QuantumCircuit, qubits, rng):
    r"""
    Add two gates that commute, then their inverses in swapped order:
    G1 G2 G1^\dagger G2^\dagger -> identity, but structure shows commuting.
    """
    q1 = rng.choice(qubits)
    q2 = rng.choice(qubits)
    # use Z on q1 and Z on q2 (commute)
    qc.z(q1); qc.z(q2)
    qc.z(q1); qc.z(q2)  # add inverses (Z self-inverse, so we simply repeat)

def add_swap_cancel_pattern(qc: QuantumCircuit, qubits, rng):
    """
    通过先对链上的 qubit 做一组 CX，然后做相反顺序的 CX 来取消。
    增加多比特相互作用的外观。
    """
    order = rng.sample(qubits, len(qubits))
    # forward CX chain
    for i in range(len(order)-1):
        qc.cx(order[i], order[i+1])
    # reverse CX chain (inverse) - this should exactly cancel the forward chain
    for i in reversed(range(len(order)-1)):
        qc.cx(order[i], order[i+1])

# 列表：构造规则（越多样越好）
RULES = [
    add_pair_U_Udg,
    add_double_cx,
    add_swap_via_cx_pair,
    add_conjugation_identity,
    add_block_plus_inverse,
    add_commuting_pair,
    add_swap_cancel_pattern
]

# ---- 生成函数 ----
def make_identity_circuit(num_qubits=4, min_blocks=4, max_blocks=10, rng=None):
    if rng is None:
        rng = random
    qc = QuantumCircuit(num_qubits)
    qubits = list(range(num_qubits))
    n_blocks = rng.randint(min_blocks, max_blocks)
    for _ in range(n_blocks):
        rule = rng.choice(RULES)
        # block_len 参数仅对部分规则有意义; 统一调用
        try:
            # some rules expect rng as argument
            rule(qc, qubits, rng)
        except TypeError:
            # fallback if rule signature different
            rule(qc, qubits, rng)
    return qc

# ---- 验证工具 ----
def is_identity_up_to_global_phase(qc: QuantumCircuit, atol=1e-8):
    """用 Operator 比较 qc 是否等于单位矩阵（允许全局相位）。"""
    try:
        op = Operator(qc).data  # 16x16 matrix for 4 qubits
    except Exception as e:
        print("Operator 计算失败：", e)
        return False
    dim = op.shape[0]
    I = np.eye(dim, dtype=complex)  # identity matrix
    
    # Check if op is identity up to global phase: op = e^{i*phi} * I
    # This means all diagonal elements should have the same phase, and off-diagonal should be ~0
    
    # Check off-diagonal elements are near zero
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
    # Normalize by first element to remove global phase
    if abs(diag_elements[0]) < 1e-12:
        return False
    
    normalized = diag_elements / diag_elements[0]
    if not np.allclose(normalized, 1.0, atol=1e-6):
        return False
        
    return True

import numpy as np

# ---- 主生成流程 ----
def main():
    rng = random.Random(RANDOM_SEED)
    total = NUM_CIRCUITS

    print(f"开始生成 {total} 个 4-qubit 单位电路 (.qasm) 到目录: {OUT_DIR}")
    start_time = datetime.now()

    iterator = range(total)
    if use_tqdm:
        iterator = tqdm(iterator, desc="生成电路")

    verified_ok = 0
    for i in iterator:
        qc = make_identity_circuit(num_qubits=NUM_QUBITS, min_blocks=MIN_BLOCKS, max_blocks=MAX_BLOCKS, rng=rng)
        # optional: 把电路正规化（可选步骤，保持结构）
        # 去除 global_phase: Qiskit handles global phase in Operator comparisons.

        # 文件名
        fname = os.path.join(OUT_DIR, f"circuit_{i+1:05d}.qasm")
        # 导出 QASM 字符串并写文件
        qasm_str = dumps(qc)
        with open(fname, "w") as f:
            f.write(qasm_str)

        # 若启用验证，验证前 VERIFY_FIRST_K 个电路（避免对全部 10000 验证）
        if (i < VERIFY_FIRST_K) and VERIFY_FIRST_K > 0:
            ok = is_identity_up_to_global_phase(qc)
            if not ok:
                print(f"警告：第 {i+1} 个电路验证失败（非 Identity）。保存为 {fname} 但建议检查构造规则）。")
            else:
                verified_ok += 1

    end_time = datetime.now()
    print(f"生成完成，耗时: {end_time - start_time}")
    if VERIFY_FIRST_K > 0:
        print(f"已验证前 {VERIFY_FIRST_K} 个电路，有 {verified_ok}/{VERIFY_FIRST_K} 个通过（通过 = 等于单位矩阵, 允许全局相位）")

if __name__ == "__main__":
    main()
