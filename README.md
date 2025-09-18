# SDE-for-Identity-Circuits

A deep learning project for generating **Parameterized Quantum Circuits (PQC)** based on **Stochastic Differential Equation (SDE) Diffusion**. Through Score Network learning of quantum circuit distributions, this project achieves end-to-end generation from noise to effective quantum identity circuits.

## ✨ Core Features

- **🧠 SDE Diffusion Generation**: Uses Score Network + Transformer architecture to train diffusion models
- **🎯 Quantum Identity Circuits**: Generates mathematically verified quantum identity operation circuits
- **⚡ Multi-Qubit Support**: Supports training and generation of 4, 5, and 6-qubit quantum circuits
- **🔄 End-to-End Pipeline**: Complete workflow from dataset generation → training → sampling → verification
- **📊 Efficient Encoding**: Matrix representation of quantum circuits (adjacency matrix + operation matrix)
- **✅ Automatic Verification**: Mathematical identity verification and QASM export of generated circuits

### Supported Operations
**Dataset Generation Uses (All Qubit Counts):**
- **Single-Qubit Gates**: H, X, Y, Z, S, S† (Clifford group gates)
- **Two-Qubit Gates**: CNOT (controlled-X) - primary entangling gate

**Circuit Encoder Also Supports:**
- **Parametric Gates**: RX, RY, RZ (rotation gates), U3 (universal single-qubit gate)
- **Additional Two-Qubit Gates**: CZ (controlled-Z), SWAP operations
- **Extended Gates**: T, T†, SX, SX† for future extensibility

**Construction Patterns:**
- **Identity Construction**: Self-inverse pairs, block-inverse patterns, conjugation methods
- **Complex Structures**: Multi-qubit entangling patterns, Clifford group combinations

## 📋 Requirements

### Dependencies
```
qiskit
torch
numpy
matplotlib
tqdm
pandas
scipy
pennylane
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/EnminZhuo/SDE-for-Identity-Circuits.git
cd SDE-for-Identity-Circuits
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation by checking core files are present:
```bash
ls -la *.py
```

## 📖 Usage

### 1. Generate Identity Circuit Datasets

#### Generate All Datasets (Recommended)
```bash
python generate_all_datasets.py
```
Interactive menu allows you to choose:
- 4-qubit circuits (10,000 circuits)
- 5-qubit circuits (30,000 circuits)
- 6-qubit circuits (60,000 circuits)
- All datasets combined

#### Generate Specific Qubit Counts
```bash
# 4-qubit circuits (using Clifford group gates: H,X,Y,Z,S,S†,CNOT)
python cllifford_bak.py

# 5-qubit circuits (same gate set as 4-qubit)
python generate_5qubit_identity_dataset.py

# 6-qubit circuits (same gate set as 4-qubit) 
python generate_6qubit_identity_dataset.py
```

### 2. Verify Generated Circuits

#### Verify Identity Properties
```bash
# Verify 5-qubit circuits
python verify_5qubit_identity_circuits.py

# Verify 6-qubit circuits  
python verify_6qubit_identity_circuits.py

# Verify all successful PQC circuits
python verify_all_successful_pqc.py
```

#### Quick Identity Check
```bash
python check_identity.py
```

### 3. Filter and Analyze Circuits

#### PQC Identity Filtering
```bash
python pqc_identity_filter.py
```
Features:
- Batch processing with progress tracking
- Detailed success/failure analysis
- Automatic result categorization
- Performance metrics and reporting

#### Comprehensive PQC Analysis
```bash
python verify_and_filter_pqc.py
```

### 4. Encode Circuits for Machine Learning

#### Batch Encoding
```bash
# Encode 5-qubit circuits
python encode_5qubit_batch.py

# Encode 6-qubit circuits
python encode_6qubit_batch.py
```

#### Custom Encoding
```python
from circuit_encoder import QuantumCircuitEncoder

encoder = QuantumCircuitEncoder(num_qubits=5)
circuit_dict = encoder.parse_qasm_file("path/to/circuit.qasm")
encoded_data = encoder.encode_circuit(circuit_dict)
```

### 5. Train SDE Score Networks

Train diffusion models (core of the project):

```bash
cd score_network/

# Train SDE diffusion models for different qubit counts
python train_score_network.py        # 4-qubit
python train_score_network_5qubit.py # 5-qubit  
python train_score_network_6qubit.py # 6-qubit
```

### 6. Generate New Circuits

Generate new circuits using trained models:

```bash
cd score_network/

# Reverse sampling from noise to generate identity circuits
python generate_identity_circuits.py        # 4-qubit generation
python generate_identity_circuits_5qubit.py # 5-qubit generation
python generate_identity_circuits_6qubit.py # 6-qubit generation
```

### 7. Visualization

```bash
# Universal PQC visualizer
python universal_pqc_visualizer.py
```

## 📁 Project Structure

```
sde_update_v1/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
│
├── 📊 Dataset Generation
│   ├── generate_all_datasets.py          # Interactive dataset generator
│   ├── cllifford_bak.py                  # 4-qubit Clifford group circuits
│   ├── generate_5qubit_identity_dataset.py # 5-qubit circuit generation (same gates)
│   └── generate_6qubit_identity_dataset.py # 6-qubit circuit generation (same gates)
│
├── 🔍 Verification & Analysis
│   ├── check_identity.py                 # Quick identity verification
│   ├── verify_5qubit_identity_circuits.py # 5-qubit verification
│   ├── verify_6qubit_identity_circuits.py # 6-qubit verification
│   ├── verify_all_successful_pqc.py      # Comprehensive verification
│   ├── pqc_identity_filter.py            # Advanced PQC filtering
│   └── verify_and_filter_pqc.py          # Complete analysis pipeline
│
├── ⚙️ Circuit Processing
│   ├── circuit_encoder.py                # QASM to structured data
│   ├── encode_5qubit_batch.py            # 5-qubit batch encoding
│   └── encode_6qubit_batch.py            # 6-qubit batch encoding
│
├── 📈 Visualization
│   └── universal_pqc_visualizer.py       # Circuit visualization tools
│
├── 🧠 SDE Score Network (Diffusion Models)
│   ├── train_score_network.py            # 4-qubit SDE training (Neural Architecture Diffusion)
│   ├── train_score_network_5qubit.py     # 5-qubit SDE training
│   ├── train_score_network_6qubit.py     # 6-qubit SDE training
│   ├── generate_identity_circuits.py     # Reverse SDE sampling (4-qubit)
│   ├── generate_identity_circuits_5qubit.py # Reverse SDE sampling (5-qubit)
│   ├── generate_identity_circuits_6qubit.py # Reverse SDE sampling (6-qubit)
│   ├── visualize.py                      # Score function & training visualization
│   └── *.pth, *.pt                      # Trained diffusion model files
│
└── 📂 Generated Data
    ├── filtered_identity_results_4qubit/ # 4-qubit verified circuits
    ├── filtered_identity_results_5qubit/ # 5-qubit verified circuits
    └── filtered_identity_results_6qubit/ # 6-qubit verified circuits
```

## 🔧 Technical Architecture

### Core Components
- **Score Network**: Transformer-based diffusion model that learns the score function of quantum circuits
- **SDE Framework**: Forward noise addition and reverse sampling to generate new circuits
- **Circuit Encoding**: Converts QASM circuits to matrix representation for deep learning training
- **Identity Verification**: Automatically verifies whether generated circuits are mathematical identity operations

### Workflow
1. **Data Preparation**: Generate large amounts of identity quantum circuits as training data
2. **Circuit Encoding**: Convert to matrix format (adjacency + operation matrices)
3. **Model Training**: Train Score Network to learn circuit distribution
4. **Circuit Generation**: Reverse sampling from noise to generate new identity circuits
5. **Result Verification**: Mathematical verification and export to QASM format

## 📊 Performance Metrics

### Dataset Sizes
- **4-Qubit**: 10,000 circuits (Clifford group: H,X,Y,Z,S,S†,CNOT)
- **5-Qubit**: 30,000 circuits (Same gate set: H,X,Y,Z,S,S†,CNOT)  
- **6-Qubit**: 60,000 circuits (Same gate set: H,X,Y,Z,S,S†,CNOT)

### Success Rates
- Typical identity verification success rate: 25-40%
- Higher success rates with optimized construction methods
- Detailed metrics available in generated reports

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Citation

If you use this code in your research, please cite:

```bibtex
@software{sde_quantum_circuits,
  title={SDE-for-Identity-Circuits: Neural Architecture Diffusion for PQC Generation},
  author={EnminZhuo},
  year={2025},
  url={https://github.com/EnminZhuo/SDE-for-Identity-Circuits},
  note={Implementation of Score-based Diffusion Models for Quantum Circuit Synthesis}
}
```

### Related Technologies
- Score-based diffusion model generation framework
- Neural Architecture Search applications in quantum circuit domain
- Transformer architecture for sequence modeling and attention mechanisms

## 🆘 Support

- Create an issue for bug reports or feature requests
- Check existing issues before creating new ones
- Provide detailed information about your environment and the problem

## ⚡ Quick Start

Complete SDE diffusion generation workflow:

```bash
# 1. Generate training data
python generate_5qubit_identity_dataset.py

# 2. Verify and filter
python pqc_identity_filter.py

# 3. Encode circuits
python encode_5qubit_batch.py

# 4. Train SDE model
cd score_network && python train_score_network_5qubit.py

# 5. Generate new circuits
python generate_identity_circuits_5qubit.py
```

---

**🎯 Built for quantum circuit research, machine learning, and educational purposes.**
