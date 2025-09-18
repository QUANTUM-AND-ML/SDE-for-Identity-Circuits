"""
Training Script for 6-Qubit Score Network with SDE Forward and Reverse Processes

This module implements:
1. Neural Architecture Diffusion Process (Section 2.1) for 6-qubit quantum circuits
2. SDE Forward Process (Equation 1): dAt = ft(At)dt + gtdw  
3. Reverse Process (Equation 2): dAt = [ft(At) - gt²∇At log pt(At)]dt + gtdw̄
4. Score Matching Objective (Equation 3): θ* = arg min_θ E_t[λ(t)E_A0 E_At|A0 ||sθ(At,t) - ∇At log pt(At)||²]
5. Score Network Training for 6-qubit quantum circuit architectures (adjacency + operation matrices)

"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import json
import os
from typing import Dict, List, Tuple, Optional, Union
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm


class QuantumCircuitDataset6Qubit(Dataset):
    """Dataset for loading encoded 6-qubit identity quantum circuit matrices from JSON file."""
    
    def __init__(self, data_file: str = "identity_circuits_6qubit_encoded.json", max_samples: int = None, max_qubits: int = 6, max_depth: int = 100):
        self.max_qubits = max_qubits
        self.max_depth = max_depth
        self.circuits = []
        
        # Try multiple potential locations for the 6-qubit identity circuits data
        possible_files = [
            data_file,  # Provided path
            os.path.join('..', data_file),  # Parent directory
            f"../{data_file}",  # Parent directory alternative
            "identity_circuits_6qubit_encoded.json",  # Default name in current dir
            "../identity_circuits_6qubit_encoded.json",  # Default name in parent dir
            "identity_circuits_encoded_6qubit.json",  # Alternative naming
            "../identity_circuits_encoded_6qubit.json",  # Alternative naming in parent
        ]
        
        found_file = None
        for check_file in possible_files:
            if os.path.exists(check_file):
                found_file = check_file
                break
        
        if found_file is None:
            raise FileNotFoundError(f"Cannot find 6-qubit identity circuits dataset. Searched for: {possible_files}")
        
        print(f"Found 6-qubit dataset at: {found_file}")
        
        # Load the identity circuits JSON file
        with open(found_file, 'r') as f:
            data = json.load(f)
                
            # Extract circuits from the encoded structure
            if 'encoded_circuits' in data:
                circuits_data = data['encoded_circuits']
                for circuit in circuits_data:
                    self.circuits.append(circuit)
                    
                # Print dataset info
                metadata = data.get('metadata', {})
                print(f"6-Qubit Dataset info:")
                print(f"  - Total circuits: {len(self.circuits)}")
                print(f"  - Max gates per circuit: {metadata.get('max_gates', 'Unknown')}")
                print(f"  - Gate matrix shape: {metadata.get('encoding_features', {}).get('gate_matrix_shape', 'Unknown')}")
                    
        if max_samples and len(self.circuits) > max_samples:
            self.circuits = self.circuits[:max_samples]
            
        print(f"Using {len(self.circuits)} 6-qubit circuits for training")
    
    def __len__(self):
        return len(self.circuits)
    
    def __getitem__(self, idx):
        """Load and return adjacency and operation matrices from 6-qubit identity circuit data."""
        circuit = self.circuits[idx]
        
        # Get matrices from identity circuits format
        adj_matrix = torch.tensor(circuit['adj_matrix'], dtype=torch.float32)
        op_matrix = torch.tensor(circuit['gate_matrix'], dtype=torch.float32)
        
        # 6-qubit circuits have:
        # - adj_matrix: [num_ops, num_ops] representing temporal dependencies
        # - op_matrix: [num_ops, 21] where 21 = 15 gate types + 6 qubit features
        
        num_ops = adj_matrix.shape[0]
        
        # Truncate or pad to max_depth operations
        if num_ops > self.max_depth:
            adj_matrix = adj_matrix[:self.max_depth, :self.max_depth]
            op_matrix = op_matrix[:self.max_depth, :]
        else:
            # Pad
            pad_ops = self.max_depth - num_ops
            adj_matrix = torch.nn.functional.pad(adj_matrix, (0, pad_ops, 0, pad_ops))
            op_matrix = torch.nn.functional.pad(op_matrix, (0, 0, 0, pad_ops))
        
        # Expected features: 15 gate types + max_qubits (6 for 6-qubit circuits)
        expected_features = 15 + self.max_qubits  # 15 + 6 = 21
        current_features = op_matrix.shape[1]
        
        # Ensure op_matrix has correct feature dimension
        if current_features != expected_features:
            if current_features < expected_features:
                pad_features = expected_features - current_features
                op_matrix = torch.nn.functional.pad(op_matrix, (0, pad_features))
            else:
                op_matrix = op_matrix[:, :expected_features]
        
        # For 6-qubit circuits, we need to convert from [num_ops, 21] to [max_depth, max_qubits, features]
        circuit_matrix = torch.zeros(self.max_depth, self.max_qubits, expected_features + self.max_qubits)
        
        for op_idx in range(min(num_ops, self.max_depth)):
            op_features = op_matrix[op_idx]
            gate_types = op_features[:15]  # First 15 are gate types
            qubit_involvement = op_features[15:]  # Last 6 are qubit involvement
            
            # Find which qubits are involved in this operation
            involved_qubits = []
            for q in range(self.max_qubits):
                if abs(qubit_involvement[q]) > 0.1:  # Threshold for involvement
                    involved_qubits.append(q)
            
            # If no qubits involved, skip this operation
            if not involved_qubits:
                continue
                
            # Place operation data at the involved qubits
            for qubit in involved_qubits:
                # Create adjacency part (simplified: connectivity with other operations on same qubit)
                adj_row = adj_matrix[op_idx] if op_idx < adj_matrix.shape[0] else torch.zeros(self.max_depth)
                adj_row = adj_row[:self.max_qubits] if len(adj_row) >= self.max_qubits else torch.nn.functional.pad(adj_row, (0, self.max_qubits - len(adj_row)))
                
                # Combine adjacency and gate features
                circuit_matrix[op_idx, qubit, :self.max_qubits] = adj_row
                circuit_matrix[op_idx, qubit, self.max_qubits:] = op_features
        
        return circuit_matrix


class NeuralArchitectureDiffusionSDE6Qubit:
    """
    Neural Architecture Diffusion SDE for 6-Qubit Quantum Circuits
    
    Key aspects from the paper adapted for 6-qubit systems:
    1. Architectures are treated as entities embedded in continuous space
    2. Forward process maps neural architecture distribution p(A0) to known prior p(AT)
    3. Variance Exploding (VE) SDE: dAt = sigma_min * (sigma_max/sigma_min)^t * sqrt(2 * log(sigma_max/sigma_min)) * dw
    4. Reverse process: dAt = [ft(At) - gt²∇At log pt(At)]dt + gtdw̄

    """
    
    def __init__(self, sigma_min: float = 0.1, sigma_max: float = 12.0, T: float = 1.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max  # Further increased for 6-qubit complexity
        self.T = T
        self.log_ratio = math.log(sigma_max / sigma_min)
        
        print(f"Initialized 6-Qubit Neural Architecture Diffusion SDE:")
        print(f"  σ_min = {sigma_min}, σ_max = {sigma_max}, T = {T}")
    
    def marginal_prob(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute marginal distribution p(At|A0) for 6-qubit circuits.
        
        Args:
            x: Initial data [batch_size, 100, 6, 27]
            t: Time steps [batch_size]
            
        Returns:
            mean: Mean of marginal distribution (same as input)
            std: Standard deviation of marginal distribution
        """
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        mean = x
        return mean, std
    
    def diffusion_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute diffusion coefficient g(t) for 6-qubit circuits.
        
        Args:
            t: Time steps [batch_size]
            
        Returns:
            Diffusion coefficient g(t)
        """
        sigma_t = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        return sigma_t * math.sqrt(2 * self.log_ratio)
    
    def sde_forward(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward SDE process for 6-qubit circuits.
        
        Args:
            x: Current state [batch_size, 100, 6, 27]
            t: Time steps [batch_size]
            
        Returns:
            drift: Drift coefficient ft(At) = 0 (no drift in VE-SDE)
            diffusion: Diffusion coefficient gt
        """
        drift = torch.zeros_like(x)  # VE-SDE has zero drift
        diffusion = self.diffusion_coeff(t)
        return drift, diffusion
    
    def sde_reverse(self, x: torch.Tensor, t: torch.Tensor, score: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reverse SDE process for 6-qubit circuits.
        
        Args:
            x: Current state [batch_size, 100, 6, 27]
            t: Time steps [batch_size]
            score: Score function ∇At log pt(At) [batch_size, 100, 6, 27]
            
        Returns:
            drift: Reverse drift coefficient
            diffusion: Reverse diffusion coefficient
        """
        drift_forward, diffusion = self.sde_forward(x, t)
        
        # Reverse drift: ft(At) - gt²∇At log pt(At)
        drift_reverse = drift_forward - (diffusion[:, None, None, None] ** 2) * score
        
        return drift_reverse, diffusion
    
    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random time steps uniformly from [0, T]."""
        return torch.rand(batch_size, device=device) * self.T


class QuantumCircuitScoreNetwork6Qubit(nn.Module):
    """
    Score Network for 6-Qubit Quantum Circuit Matrices following DiffusionNAG architecture.
    
    Input: Combined quantum circuit tensor [batch, max_depth, 6, 27] (adj + op matrices)
    Output: Score predictions [batch, max_depth, 6, 27] for denoising
    """
    
    def __init__(self, 
                 max_depth: int = 100,
                 max_qubits: int = 6,
                 hidden_dim: int = 256,  # Significantly increased for 6-qubit complexity
                 num_transformer_blocks: int = 10,  # More blocks for higher capacity
                 num_attention_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.max_depth = max_depth
        self.max_qubits = max_qubits
        self.hidden_dim = hidden_dim
        self.input_features = max_qubits + (15 + max_qubits)  # 6 + (15 + 6) = 27
        
        # Input projection
        self.input_projection = nn.Linear(self.input_features, hidden_dim)
        
        # Embeddings
        self.time_embedding = SinusoidalTimeEmbedding6Qubit(hidden_dim)
        
        # Positional embeddings for 6-qubit quantum circuit DAG structure
        self.depth_embedding = nn.Embedding(max_depth, hidden_dim)
        self.qubit_embedding = nn.Embedding(max_qubits, hidden_dim)
        
        # Operation embeddings
        self.operation_embedding = nn.Linear(self.input_features, hidden_dim)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock6Qubit(
                hidden_dim=hidden_dim,
                num_heads=num_attention_heads,
                dropout=dropout
            )
            for _ in range(num_transformer_blocks)
        ])
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Score prediction head - deeper network for 6-qubit complexity
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.input_features)
        )
        
        # Create mask for 6-qubit DAG constraints
        self.register_buffer('dag_mask', self._create_dag_mask())
        
        # Prevent score explosion
        self.score_scale = nn.Parameter(torch.tensor(2.0))  # Conservative for 6-qubit
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _create_dag_mask(self):
        """Create DAG mask for 6-qubit circuits."""
        mask = torch.ones(self.max_depth, self.max_qubits, self.input_features)
        
        for depth in range(self.max_depth):
            for i in range(self.max_qubits):
                for j in range(self.max_qubits):  # First max_qubits features are adjacency
                    if i > j:  # Lower triangular element - should be zero
                        mask[depth, i, j] = 0.0
        
        return mask
    
    def _init_weights(self, module):
        """Initialize weights for 6-qubit model with conservative values."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.005)  # Very conservative initialization
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.005)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for 6-qubit score network.
        
        Args:
            x: Circuit matrices [batch, 100, 6, 27]
            t: Time steps [batch]
            
        Returns:
            Score predictions [batch, 100, 6, 27]
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Operation embedding
        embops = self.operation_embedding(x)
        
        # Time embedding
        time_emb = self.time_embedding(t)
        time_emb = time_emb.unsqueeze(1).unsqueeze(2)
        time_emb = time_emb.expand(-1, self.max_depth, self.max_qubits, -1)
        
        # Positional embeddings
        depth_indices = torch.arange(self.max_depth, device=device).unsqueeze(0).unsqueeze(-1)
        depth_indices = depth_indices.expand(batch_size, -1, self.max_qubits)
        depth_emb = self.depth_embedding(depth_indices)
        
        qubit_indices = torch.arange(self.max_qubits, device=device).unsqueeze(0).unsqueeze(0)
        qubit_indices = qubit_indices.expand(batch_size, self.max_depth, -1)
        qubit_emb = self.qubit_embedding(qubit_indices)
        
        # Combine embeddings
        h = embops + depth_emb + qubit_emb + time_emb
        
        # Reshape for transformer processing
        seq_len = self.max_depth * self.max_qubits
        h = h.view(batch_size, seq_len, self.hidden_dim)
        
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            h = transformer_block(h)
        
        # Layer normalization
        h = self.layer_norm(h)
        
        # Reshape back to circuit dimensions
        h = h.view(batch_size, self.max_depth, self.max_qubits, self.hidden_dim)
        
        # Generate score predictions
        raw_scores = self.score_head(h)
        scores_masked = raw_scores * self.dag_mask.unsqueeze(0)
        scores_normalized = torch.tanh(scores_masked)
        scores = scores_normalized * self.score_scale
        scores = torch.clamp(scores, min=-6.0, max=6.0)  # Conservative bounds
        
        return scores


class SinusoidalTimeEmbedding6Qubit(nn.Module):
    """Sinusoidal embedding for diffusion time steps in 6-qubit circuits."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        freqs = torch.exp(torch.arange(0, hidden_dim, 2).float() * 
                         -(math.log(10000.0) / hidden_dim))
        self.register_buffer('freqs', freqs)
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        time_freqs = time.unsqueeze(-1) * self.freqs.unsqueeze(0)
        
        sin_emb = torch.sin(time_freqs)
        cos_emb = torch.cos(time_freqs)
        
        time_emb = torch.stack([sin_emb, cos_emb], dim=-1)
        time_emb = time_emb.view(time.shape[0], self.hidden_dim)
        
        return time_emb


class TransformerBlock6Qubit(nn.Module):
    """Transformer block optimized for 6-qubit quantum circuit processing."""
    
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),  # Conservative expansion for stability
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        
        # Feed-forward network
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        return x


def main():
    """Main training function for 6-qubit circuits."""
    # Configuration for 6-Qubit Identity Circuits
    config = {
        'batch_size': 8,  # Reduced due to significantly increased model size
        'epochs': 20,  # More epochs for very complex system
        'hidden_dim': 256,  # Increased hidden dimension for capacity
        'num_transformer_blocks': 10,  # More blocks for higher capacity
        'num_attention_heads': 8,
        'dropout': 0.2,  # Higher dropout for regularization
        'sigma_min': 0.1,
        'sigma_max': 12.0,  # High noise for 6-qubit complexity
        'T': 1.0,
        'data_file': '../identity_circuits_6qubit_encoded.json',  # 6-qubit circuits file
        'save_path': 'identity_score_network_6qubit.pth',
        'max_depth': 100,  # Maximum operations per circuit
        'max_qubits': 6,   # 6 qubits for this model
        'max_samples': 8000,  # Many samples needed for complex system
        'learning_rate': 5e-5,  # Lower learning rate for stability
        'patience': 15  # More patience for convergence
    }
    
    print("Initializing 6-Qubit Quantum Circuit Score Network Training")
    print("=" * 70)
    print("⚠️  Note: 6-qubit training requires significant computational resources!")
    print(f"Expected memory usage: ~8-12GB GPU memory")
    print(f"Expected training time: 6-12 hours depending on hardware")
    print("=" * 70)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
    # Dataset and DataLoader for 6-Qubit Identity Circuits
    try:
        dataset = QuantumCircuitDataset6Qubit(
            data_file=config['data_file'],
            max_samples=config['max_samples'],
            max_qubits=config['max_qubits'],
            max_depth=config['max_depth']
        )
        print(f"Loaded {len(dataset)} 6-qubit identity circuit samples")
        
        if len(dataset) == 0:
            print("No 6-qubit encoded circuits found! Please prepare 6-qubit dataset first.")
            return
        
        # Train/validation split
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False) if val_size > 0 else None
        
        # Initialize Neural Architecture Diffusion SDE for 6-qubit
        sde = NeuralArchitectureDiffusionSDE6Qubit(
            sigma_min=config['sigma_min'],
            sigma_max=config['sigma_max'],
            T=config['T']
        )
        
        # Initialize Score Network for 6-Qubit Identity Circuits
        model = QuantumCircuitScoreNetwork6Qubit(
            max_depth=config['max_depth'],
            max_qubits=config['max_qubits'],
            hidden_dim=config['hidden_dim'],
            num_transformer_blocks=config['num_transformer_blocks'],
            num_attention_heads=config['num_attention_heads'],
            dropout=config['dropout']
        )
        
        # Print model size
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model Parameters: {total_params:,} total, {trainable_params:,} trainable")
        print(f"Estimated model size: {total_params * 4 / 1e6:.1f} MB")
        
        # Use the same trainer class from the original implementation
        from train_score_network import ScoreNetworkTrainer
        trainer = ScoreNetworkTrainer(model, sde, device)
        
        # Override optimizer with lower learning rate
        trainer.optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            trainer.optimizer, 
            mode='min', 
            factor=0.7, 
            patience=config['patience']
        )
        
        # Start training
        print("\nStarting 6-Qubit Training...")
        print("This will take a long time - please be patient!")
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config['epochs'],
            save_path=config['save_path']
        )
        
        # Plot training progress
        trainer.plot_losses()
        
        print(f"\n6-Qubit Score Network Training Completed!")
        print(f"Model saved to: {config['save_path']}")
        print("="*70)
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please ensure you have prepared the 6-qubit training dataset first.")
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"❌ GPU Memory Error: {e}")
            print("💡 Try reducing batch_size or hidden_dim in config")
            print("💡 Consider using gradient checkpointing or mixed precision training")
        else:
            print(f"❌ Runtime Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
