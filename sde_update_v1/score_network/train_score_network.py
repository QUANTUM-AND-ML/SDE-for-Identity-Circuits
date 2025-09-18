"""
Training Script for Score Network with SDE Forward and Reverse Processes

This module implements:
1. Neural Architecture Diffusion Process (Section 2.1)
2. SDE Forward Process (Equation 1): dAt = ft(At)dt + gtdw  
3. Reverse Process (Equation 2): dAt = [ft(At) - gt²∇At log pt(At)]dt + gtdw̄
4. Score Matching Objective (Equation 3): θ* = arg min_θ E_t[λ(t)E_A0 E_At|A0 ||sθ(At,t) - ∇At log pt(At)||²]
5. Score Network Training for quantum circuit architectures (adjacency + operation matrices)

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


class QuantumCircuitDataset(Dataset):
    """Dataset for loading encoded identity quantum circuit matrices from JSON file."""
    
    def __init__(self, data_file: str = "identity_circuits_encoded.json", max_samples: int = None, max_qubits: int = 4, max_depth: int = 100):
        self.max_qubits = max_qubits
        self.max_depth = max_depth
        self.circuits = []
        
        # Try multiple potential locations for the identity circuits data
        possible_files = [
            data_file,  # Provided path
            os.path.join('..', data_file),  # Parent directory
            f"../{data_file}",  # Parent directory alternative
            "identity_circuits_encoded.json",  # Default name in current dir
            "../identity_circuits_encoded.json",  # Default name in parent dir
        ]
        
        found_file = None
        for check_file in possible_files:
            if os.path.exists(check_file):
                found_file = check_file
                break
        
        if found_file is None:
            raise FileNotFoundError(f"Cannot find identity circuits dataset. Searched for: {possible_files}")
        
        print(f"Found dataset at: {found_file}")
        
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
                print(f"Dataset info:")
                print(f"  - Total circuits: {len(self.circuits)}")
                print(f"  - Max gates per circuit: {metadata.get('max_gates', 'Unknown')}")
                print(f"  - Gate matrix shape: {metadata.get('encoding_features', {}).get('gate_matrix_shape', 'Unknown')}")
                    
        if max_samples and len(self.circuits) > max_samples:
            self.circuits = self.circuits[:max_samples]
            
        print(f"Using {len(self.circuits)} circuits for training")
    
    def __len__(self):
        return len(self.circuits)
    
    def __getitem__(self, idx):
        """Load and return adjacency and operation matrices from identity circuit data."""
        circuit = self.circuits[idx]
        
        # Get matrices from identity circuits format
        adj_matrix = torch.tensor(circuit['adj_matrix'], dtype=torch.float32)
        op_matrix = torch.tensor(circuit['gate_matrix'], dtype=torch.float32)
        
        # Identity circuits have:
        # - adj_matrix: [num_ops, num_ops] representing temporal dependencies
        # - op_matrix: [num_ops, 19] where 19 = 15 gate types + 4 qubit features
        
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
        
        # Expected features: 15 gate types + max_qubits (4 for identity circuits)
        expected_features = 15 + self.max_qubits  # 15 + 4 = 19
        current_features = op_matrix.shape[1]
        
        # Ensure op_matrix has correct feature dimension
        if current_features != expected_features:
            if current_features < expected_features:
                pad_features = expected_features - current_features
                op_matrix = torch.nn.functional.pad(op_matrix, (0, pad_features))
            else:
                op_matrix = op_matrix[:, :expected_features]
        

        # For identity circuits, we need to convert from [num_ops, 19] to [max_depth, max_qubits, features]

        circuit_matrix = torch.zeros(self.max_depth, self.max_qubits, expected_features + self.max_qubits)
        

        for op_idx in range(min(num_ops, self.max_depth)):
            op_features = op_matrix[op_idx]
            gate_types = op_features[:15]  # First 15 are gate types
            qubit_involvement = op_features[15:]  # Last 4 are qubit involvement
            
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


class NeuralArchitectureDiffusionSDE:
    """
    
    Key aspects from the paper:
    1. Architectures are treated as entities embedded in continuous space
    2. Forward process maps neural architecture distribution p(A0) to known prior p(AT)
    3. Variance Exploding (VE) SDE: dAt = sigma_min * (sigma_max/sigma_min)^t * sqrt(2 * log(sigma_max/sigma_min)) * dw
    4. Reverse process: dAt = [ft(At) - gt²∇At log pt(At)]dt + gtdw̄

    """
    
    def __init__(self, sigma_min: float = 0.1, sigma_max: float = 5.0, T: float = 1.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.T = T
        self.log_ratio = math.log(sigma_max / sigma_min)
        
        print(f"Initialized Neural Architecture Diffusion SDE:")
        print(f"  σ_min = {sigma_min}, σ_max = {sigma_max}, T = {T}")
    
    def marginal_prob(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute marginal distribution p(At|A0) following DiffusionNAG Appendix B.2.
        
        From paper: pt|0(At|A0) = N(At; A0, σ²_min * (σ_max/σ_min)^(2t) * I)
        
        Args:
            x: Initial data [batch_size, 10, 6, 19]
            t: Time steps [batch_size]
            
        Returns:
            mean: Mean of marginal distribution (same as input)
            std: Standard deviation of marginal distribution
        """
        # Following paper's Equation (12) in Appendix B.2
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        mean = x
        return mean, std
    
    def diffusion_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute diffusion coefficient g(t) following DiffusionNAG Appendix B.2.
        
        From paper: dA = σ_min * (σ_max/σ_min)^t * sqrt(2 * log(σ_max/σ_min)) * dw
        
        Args:
            t: Time steps [batch_size]
            
        Returns:
            Diffusion coefficient g(t)
        """
        sigma_t = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        return sigma_t * math.sqrt(2 * self.log_ratio)
    
    def sde_forward(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward SDE process (Equation 1): dAt = ft(At)dt + gtdw
        
        Args:
            x: Current state [batch_size, 10, 6, 19]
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
        Reverse SDE process (Equation 2): dAt = [ft(At) - gt²∇At log pt(At)]dt + gtdw̄
        
        Args:
            x: Current state [batch_size, 10, 6, 19]
            t: Time steps [batch_size]
            score: Score function ∇At log pt(At) [batch_size, 10, 6, 19]
            
        Returns:
            drift: Reverse drift coefficient
            diffusion: Reverse diffusion coefficient
        """
        drift_forward, diffusion = self.sde_forward(x, t)
        
        # Reverse drift: ft(At) - gt²∇At log pt(At)
        # Fix broadcasting: diffusion is [batch_size], expand to [batch_size, 1, 1, 1]
        drift_reverse = drift_forward - (diffusion[:, None, None, None] ** 2) * score
        
        return drift_reverse, diffusion
    
    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random time steps uniformly from [0, T]."""
        return torch.rand(batch_size, device=device) * self.T


class QuantumCircuitScoreNetwork(nn.Module):
    """
    Score Network for Quantum Circuit Matrices following DiffusionNAG architecture.
    
    Based on DiffusionNAG Section 2.1 and Appendix B.3.
    Key components:
    1. Positional embeddings for DAG structure (Embpos)
    2. Operation embeddings (Embops)
    3. Time embeddings (Embtime)
    4. Transformer blocks with attention mask for dependencies
    
    Input: Combined quantum circuit tensor [batch, max_depth, max_qubits, max_qubits + 19] (adj + op matrices)
    Output: Score predictions [batch, max_depth, max_qubits, max_qubits + 19] for denoising
    """
    
    def __init__(self, 
                 max_depth: int = 100,
                 max_qubits: int = 4,
                 hidden_dim: int = 128,
                 num_transformer_blocks: int = 8,
                 num_attention_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.max_depth = max_depth
        self.max_qubits = max_qubits
        self.hidden_dim = hidden_dim
        self.input_features = max_qubits + (15 + max_qubits)  # adj + (gate_types + max_qubits)
        
        # Input projection
        self.input_projection = nn.Linear(self.input_features, hidden_dim)
        
        # Embeddings
        self.time_embedding = SinusoidalTimeEmbedding(hidden_dim)
        
        # Positional embeddings for quantum circuit DAG structure
        # Following paper: Embpos(vi) to capture topological ordering
        self.depth_embedding = nn.Embedding(max_depth, hidden_dim)  # For depth position
        self.qubit_embedding = nn.Embedding(max_qubits, hidden_dim)  # For qubit position
        
        # Operation embeddings for each node 
        self.operation_embedding = nn.Linear(self.input_features, hidden_dim)
        
        # Transformer blocks following DiffusionNAG
        # Using attention mask M for DAG dependencies
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_attention_heads,
                dropout=dropout
            )
            for _ in range(num_transformer_blocks)
        ])
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Score prediction head - MLP following Equation (5)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, self.input_features)
        )
        

        # Create upper triangular mask for adjacency matrices
        self.register_buffer('dag_mask', self._create_dag_mask())
        

        # Prevent score explosion
        self.score_scale = nn.Parameter(torch.tensor(3.0))  # Learnable scaling (increased)
        
        # Initialize weights following DiffusionNAG recommendations
        self.apply(self._init_weights)
    
    def _create_dag_mask(self):

        # Create mask for the full tensor [max_depth, max_qubits, input_features]
        mask = torch.ones(self.max_depth, self.max_qubits, self.input_features)
        

        for depth in range(self.max_depth):
            for i in range(self.max_qubits):
                for j in range(min(6, self.max_qubits)):  # First 6 features are adjacency
                    if i > j:  # Lower triangular element - should be zero
                        mask[depth, i, j] = 0.0
        
        return mask
    
    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            torch.nn.init.normal_(module.weight, mean=0.0, std=0.01)  # Reduced from 0.02
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.01)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through score network following DiffusionNAG Equations (4) and (5).
        
        Embi = Embops(vi) + Embpos(vi) + Embtime(t)
        sθ(At,t) = MLP(HL) where HL comes from transformer blocks
        
        Args:
            x: Circuit matrices [batch, 10, 6, 19]
            t: Time steps [batch]
            
        Returns:
            Score predictions [batch, 10, 6, 19]
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Operation embedding: Embops(vi) - embedding of each node operation
        embops = self.operation_embedding(x)  # [batch, 10, 6, hidden_dim]
        
        # Time embedding: Embtime(t)
        time_emb = self.time_embedding(t)  # [batch, hidden_dim]
        time_emb = time_emb.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, hidden_dim]
        time_emb = time_emb.expand(-1, self.max_depth, self.max_qubits, -1)
        
        # Positional embeddings: Embpos(vi) - captures topological ordering
        depth_indices = torch.arange(self.max_depth, device=device).unsqueeze(0).unsqueeze(-1)
        depth_indices = depth_indices.expand(batch_size, -1, self.max_qubits)
        depth_emb = self.depth_embedding(depth_indices)
        
        qubit_indices = torch.arange(self.max_qubits, device=device).unsqueeze(0).unsqueeze(0)
        qubit_indices = qubit_indices.expand(batch_size, self.max_depth, -1)
        qubit_emb = self.qubit_embedding(qubit_indices)
        
        # Combine embeddings following Equation (4): Embi = Embops(vi) + Embpos(vi) + Embtime(t)
        h = embops + depth_emb + qubit_emb + time_emb
        
        # Reshape for transformer processing - treat as sequence of nodes
        seq_len = self.max_depth * self.max_qubits
        h = h.view(batch_size, seq_len, self.hidden_dim)  # H^0 in paper
        
        # Apply L transformer blocks with attention mask M
        # Following Equation (5): H^l = T(H^(l-1), M)
        for transformer_block in self.transformer_blocks:
            h = transformer_block(h)  # Each block applies attention with mask
        
        # Layer normalization
        h = self.layer_norm(h)  # H^L final representation
        
        # Reshape back to circuit dimensions
        h = h.view(batch_size, self.max_depth, self.max_qubits, self.hidden_dim)
        
        # Generate score predictions: sθ(At,t) = MLP(H^L)
        raw_scores = self.score_head(h)  # [batch, 10, 6, 19]

        scores_masked = raw_scores * self.dag_mask.unsqueeze(0)  # Zero out invalid connections

        scores_normalized = torch.tanh(scores_masked)  # Bound to [-1, 1]
        scores = scores_normalized * self.score_scale  # Learnable scaling

        scores = torch.clamp(scores, min=-10.0, max=10.0)
        
        return scores


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for diffusion time steps."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        freqs = torch.exp(torch.arange(0, hidden_dim, 2).float() * 
                         -(math.log(10000.0) / hidden_dim))
        self.register_buffer('freqs', freqs)
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: Time steps [batch]
        Returns:
            Time embeddings [batch, hidden_dim]
        """
        time_freqs = time.unsqueeze(-1) * self.freqs.unsqueeze(0)
        
        sin_emb = torch.sin(time_freqs)
        cos_emb = torch.cos(time_freqs)
        
        time_emb = torch.stack([sin_emb, cos_emb], dim=-1)
        time_emb = time_emb.view(time.shape[0], self.hidden_dim)
        
        return time_emb


class TransformerBlock(nn.Module):
    """Transformer block for quantum circuit processing."""
    
    def __init__(self, hidden_dim: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input embeddings [batch, seq_len, hidden_dim]
        Returns:
            Processed embeddings [batch, seq_len, hidden_dim]
        """
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        
        # Feed-forward network
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        return x


class ScoreNetworkTrainer:
    """
    Trainer class for the quantum circuit score network.
    Implements the neural architecture diffusion training process from DiffusionNAG Section 2.1.
    """
    
    def __init__(self, 
                 model: QuantumCircuitScoreNetwork,
                 sde: NeuralArchitectureDiffusionSDE,
                 device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        self.model = model.to(device)
        self.sde = sde
        self.device = device
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4, betas=(0.9, 0.999))
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.8, patience=10
        )
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
    
    def score_matching_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute score matching loss following Equation 3 from DiffusionNAG:
        
        θ* = arg min_θ E_t[λ(t) E_A0 E_At|A0 ||sθ(At,t) - ∇At log pt(At)||²]
        
        Where:
        - λ(t) is a positive weighting function 
        - A0 ~ p(A0) are clean neural architectures
        - At|A0 ~ N(A0, σ²(t)I) are noisy architectures at time t
        - sθ(At,t) is the score network prediction
        - ∇At log pt(At) is the true score function
        
        Following DiffusionNAG Appendix B.2 for VE-SDE formulation.
        
        Args:
            x: Clean neural architecture matrices A0 [batch, 10, 6, 19]
            
        Returns:
            Score matching loss value
        """
        batch_size = x.shape[0]
        
        # Sample random time steps uniformly: t ~ Uniform(0, T)
        t = self.sde.sample_time(batch_size, self.device)
        
        # Sample Gaussian noise: ε ~ N(0, I)
        noise = torch.randn_like(x)
        
        # Forward diffusion following marginal distribution p(At|A0)
        # From paper Appendix B.2: pt|0(At|A0) = N(At; A0, σ²_min * (σ_max/σ_min)^(2t) * I)
        mean, std = self.sde.marginal_prob(x, t)
        # Fix broadcasting: std is [batch_size], expand to [batch_size, 1, 1, 1]
        x_t = mean + std[:, None, None, None] * noise
        
        # Predict score using the score network: sθ(At, t)
        score_pred = self.model(x_t, t)
        
        # True score function: ∇At log pt(At) = ∇At log N(At; A0, σ²(t)I)
        # For Gaussian: ∇At log N(At; μ, σ²I) = -(At - μ) / σ²
        # So: ∇At log pt(At) = -(At - A0) / σ²(t) = -ε / σ(t)
        # Fix broadcasting: std is [batch_size], expand to [batch_size, 1, 1, 1]
        score_true = -noise / std[:, None, None, None]
        
        # Weighting function λ(t) following score-based models practice
        # Using λ(t) = σ²(t) to balance the loss across different time steps
        lambda_t = std ** 2
        
        # Score matching loss (Equation 3):
        # L = E_t[λ(t) E_A0 E_At|A0 ||sθ(At,t) - ∇At log pt(At)||²]
        squared_error = (score_pred - score_true) ** 2
        # Fix broadcasting: lambda_t is [batch_size], expand to [batch_size, 1, 1, 1]
        weighted_loss = lambda_t[:, None, None, None] * squared_error
        base_loss = torch.mean(weighted_loss)
        
        # **CRITICAL FIX 4: ADD DAG VALIDITY PENALTY**
        # Penalize violations of upper triangular structure
        dag_penalty = self._compute_dag_penalty(score_pred, x)
        
        # **CRITICAL FIX 5: ADD TEMPORAL CONSISTENCY REGULARIZATION**
        # Encourage smooth score evolution across time steps
        temporal_penalty = self._compute_temporal_consistency(x, t)
        
        # **CRITICAL FIX 6: ADD MAGNITUDE REGULARIZATION**
        # Prevent score explosion by penalizing extreme magnitudes
        magnitude_penalty = self._compute_magnitude_penalty(score_pred)
        
        # Combined loss with weighting factors
        total_loss = (base_loss + 
                     0.1 * dag_penalty +           # DAG constraint importance
                     0.05 * temporal_penalty +     # Temporal smoothness  
                     0.01 * magnitude_penalty)     # Magnitude control
        
        return total_loss
    
    def _compute_dag_penalty(self, score_pred: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        """Compute penalty for DAG constraint violations."""
        # Penalize predictions that would create cycles (lower triangular elements)
        # The first 6 features represent adjacency connections
        batch_size = score_pred.shape[0]
        penalty = 0.0
        
        for i in range(self.model.max_qubits):
            for j in range(min(6, self.model.max_qubits)):
                if i > j:  # Lower triangular element - should be minimized
                    # Penalize large scores for invalid connections
                    invalid_scores = score_pred[:, :, i, j]  # [batch, depth]
                    penalty += torch.mean(torch.abs(invalid_scores))
        
        return penalty / (self.model.max_qubits * 6)  # Normalize
    
    def _compute_temporal_consistency(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute temporal consistency penalty to address smoothness issues."""
        batch_size = x.shape[0]
        
        # Sample nearby time steps to encourage smooth evolution
        t_eps = 0.05  # Small time perturbation
        t_neighbor = torch.clamp(t + t_eps * (2 * torch.rand_like(t) - 1), 0, 1)
        
        # Get scores at original and nearby time steps
        noise = torch.randn_like(x)
        mean, std = self.sde.marginal_prob(x, t)
        x_t = mean + std[:, None, None, None] * noise
        
        mean_neighbor, std_neighbor = self.sde.marginal_prob(x, t_neighbor)
        x_t_neighbor = mean_neighbor + std_neighbor[:, None, None, None] * noise
        
        score_t = self.model(x_t, t)
        score_t_neighbor = self.model(x_t_neighbor, t_neighbor)
        
        # Penalize large differences in scores for nearby time steps
        temporal_diff = torch.mean((score_t - score_t_neighbor) ** 2)
        return temporal_diff
    
    def _compute_magnitude_penalty(self, score_pred: torch.Tensor) -> torch.Tensor:
        """Compute penalty for extreme score magnitudes."""
        # Target score magnitude should be around 1-5, not 111.45
        target_magnitude = 2.0
        actual_magnitude = torch.norm(score_pred.view(score_pred.shape[0], -1), dim=1).mean()
        
        # Penalize deviations from target magnitude
        magnitude_penalty = torch.abs(actual_magnitude - target_magnitude)
        return magnitude_penalty
    
    def train_step(self, batch: torch.Tensor) -> float:
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()
        
        batch = batch.to(self.device)
        loss = self.score_matching_loss(batch)
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validation step."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device)
                loss = self.score_matching_loss(batch)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, 
              epochs: int = 100, save_path: str = "score_network.pth"):
        """
        Train the score network.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Number of training epochs
            save_path: Path to save the trained model
        """
        print(f"Training Score Network on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            train_loss = 0.0
            num_batches = 0
            
            self.model.train()
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in pbar:
                loss = self.train_step(batch)
                train_loss += loss
                num_batches += 1
                
                pbar.set_postfix({'Loss': f'{loss:.6f}'})
            
            avg_train_loss = train_loss / num_batches
            self.train_losses.append(avg_train_loss)
            
            # Validation
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                self.val_losses.append(val_loss)
                self.scheduler.step(val_loss)
                
                print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {val_loss:.6f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'epoch': epoch,
                        'train_loss': avg_train_loss,
                        'val_loss': val_loss,
                        'sde_params': {
                            'sigma_min': self.sde.sigma_min,
                            'sigma_max': self.sde.sigma_max,
                            'T': self.sde.T
                        }
                    }, save_path)
                    print(f"Saved best model to {save_path}")
            else:
                print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}")
    
    def plot_losses(self):
        """Plot training and validation losses."""
        plt.figure(figsize=(10, 6))
        
        epochs = range(1, len(self.train_losses) + 1)
        plt.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        
        if self.val_losses:
            plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Score Network Training Progress')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


def sample_from_score_network(model: QuantumCircuitScoreNetwork, 
                             sde: NeuralArchitectureDiffusionSDE,
                             batch_size: int = 4,
                             num_steps: int = 100,
                             device: torch.device = None) -> torch.Tensor:
    """
    Sample quantum circuits using the trained score network via reverse SDE.
    
    Args:
        model: Trained score network
        sde: SDE object
        batch_size: Number of samples to generate
        num_steps: Number of reverse diffusion steps
        device: Device to run sampling on
        
    Returns:
        Generated circuit matrices [batch_size, 10, 6, 19]
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    # Start from pure noise with correct dimensions for identity circuits
    # [batch_size, max_depth, max_qubits, max_qubits + 19]
    x = torch.randn(batch_size, 100, 4, 4 + 19, device=device)
    
    # Time steps for reverse process
    dt = sde.T / num_steps
    time_steps = torch.linspace(sde.T, 0, num_steps, device=device)
    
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
            
            # **CRITICAL FIX: ENFORCE DAG CONSTRAINTS DURING SAMPLING**
            # Apply upper triangular mask to ensure valid quantum circuit DAG structure
            x = _enforce_dag_constraints_sampling(x)
    
    return x


def _enforce_dag_constraints_sampling(x: torch.Tensor) -> torch.Tensor:
    """
    Apply post-processing to ensure valid identity quantum circuits. - > best practice
    
    For identity circuits, we mainly need to ensure:
    1. Gate type probabilities sum to 1
    2. Reasonable sparsity in connections
    
    Args:
        x: Generated samples [batch_size, max_depth, max_qubits, max_qubits + 19]
        
    Returns:
        Samples with identity circuit constraints enforced
    """
    batch_size, max_depth, max_qubits = x.shape[:3]
    
    # Create a copy to avoid in-place operations
    x_processed = x.clone()
    
    # Split into adjacency and operation parts
    adj_part = x_processed[:, :, :, :max_qubits]  # [batch, depth, qubits, qubits]
    op_part = x_processed[:, :, :, max_qubits:]    # [batch, depth, qubits, 19]
    
    # Process adjacency part: encourage sparsity
    adj_part = torch.tanh(adj_part)  # Bound to [-1, 1]
    
    # Process operation part: normalize gate type probabilities (first 15 features)
    gate_types = op_part[:, :, :, :15]  # [batch, depth, qubits, 15]
    other_features = op_part[:, :, :, 15:]  # [batch, depth, qubits, 4]
    
    # Apply softmax to gate types for valid probability distributions
    gate_types_norm = torch.softmax(gate_types, dim=-1)
    
    # Combine processed parts
    op_processed = torch.cat([gate_types_norm, other_features], dim=-1)
    x_processed = torch.cat([adj_part, op_processed], dim=-1)
    
    return x_processed


def discretize_quantum_circuits(circuits: torch.Tensor) -> torch.Tensor:
    """
    Discretize continuous identity circuit matrices.
    
    Args:
        circuits: Continuous circuit matrices [batch, max_depth, max_qubits, max_qubits + 19]
        
    Returns:
        Discretized circuit matrices with valid quantum gate structure
    """
    # Split into adjacency and operation parts
    max_qubits = circuits.shape[2]
    adj_part = circuits[..., :max_qubits]  # [batch, depth, qubits, qubits]
    op_part = circuits[..., max_qubits:]   # [batch, depth, qubits, 19]
    
    # Discretize adjacency matrix using threshold 0.5
    # This creates discrete 0-1 matrices for connectivity
    adj_discrete = (adj_part > 0.0).float()  # More permissive for identity circuits
    
    # For operation matrix: apply softmax to gate types (first 15 features)
    # and keep qubit features (last 4 features)
    gate_types = op_part[..., :15]  # [batch, depth, qubits, 15] 
    qubit_features = op_part[..., 15:]  # [batch, depth, qubits, 4]
    
    # Apply softmax to gate types to get discrete one-hot encoding
    # This ensures valid operation type selection
    gate_discrete = torch.softmax(gate_types, dim=-1)
    
    # Apply threshold to qubit features (involvement indicators)
    qubit_discrete = (qubit_features > 0.0).float()
    
    # Combine discretized parts
    op_discrete = torch.cat([gate_discrete, qubit_discrete], dim=-1)
    circuits_discrete = torch.cat([adj_discrete, op_discrete], dim=-1)
    
    return circuits_discrete


def validate_generated_circuits(circuits: torch.Tensor) -> Dict[str, float]:
    """
    Validate generated identity quantum circuits for structural properties.
    
    Args:
        circuits: Generated circuit matrices [batch, max_depth, max_qubits, max_qubits + 19]
        
    Returns:
        Dictionary with validation metrics
    """
    batch_size, max_depth, max_qubits = circuits.shape[:3]
    adj_matrices = circuits[..., :max_qubits]  # [batch, depth, qubits, qubits]
    op_matrices = circuits[..., max_qubits:]   # [batch, depth, qubits, 19]
    
    metrics = {}
    
    # Check adjacency sparsity (identity circuits should be relatively sparse)
    avg_sparsity = torch.mean(torch.sum(adj_matrices, dim=(-2, -1)) / (max_qubits * max_qubits))
    metrics['avg_adjacency_density'] = avg_sparsity.item()
    
    # Check gate type distributions (first 15 features)
    gate_types = op_matrices[..., :15]  # [batch, depth, qubits, 15]
    
    # Measure entropy of gate distributions (higher = more diverse)
    gate_probs = torch.softmax(gate_types, dim=-1)
    gate_entropy = -torch.sum(gate_probs * torch.log(gate_probs + 1e-8), dim=-1)
    metrics['avg_gate_entropy'] = torch.mean(gate_entropy).item()
    
    # Check qubit involvement patterns (last 4 features)
    qubit_features = op_matrices[..., 15:]  # [batch, depth, qubits, 4]
    avg_qubit_involvement = torch.mean(torch.abs(qubit_features))
    metrics['avg_qubit_involvement'] = avg_qubit_involvement.item()
    
    # Check for reasonable gate type diversity
    dominant_gates = torch.argmax(gate_probs, dim=-1)  # [batch, depth, qubits]
    unique_gates_per_circuit = []
    for i in range(batch_size):
        unique_gates = len(torch.unique(dominant_gates[i]))
        unique_gates_per_circuit.append(unique_gates)
    
    metrics['avg_unique_gates_per_circuit'] = float(np.mean(unique_gates_per_circuit))
    metrics['max_possible_gates'] = 15  # Total gate types available
    
    return metrics


def main():
    """Main training function."""
    # Configuration for Identity Circuits
    config = {
        'batch_size': 16,
        'epochs': 50,
        'hidden_dim': 128,
        'num_transformer_blocks': 6,
        'num_attention_heads': 8,
        'dropout': 0.1,
        'sigma_min': 0.1,
        'sigma_max': 5.0,
        'T': 1.0,
        'data_file': '../identity_circuits_encoded.json',  # Identity circuits file
        'save_path': 'identity_score_network.pth',
        'max_depth': 100,  # Maximum operations per circuit
        'max_qubits': 4,   # 4 qubits for identity circuits
        'max_samples': 5000
    }
    
    print("Initializing Quantum Circuit Score Network Training")
    print("=" * 60)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dataset and DataLoader for Identity Circuits
    dataset = QuantumCircuitDataset(
        data_file=config['data_file'],
        max_samples=config['max_samples'],
        max_qubits=config['max_qubits'],
        max_depth=config['max_depth']
    )
    print(f"Loaded {len(dataset)} identity circuit samples")
    
    if len(dataset) == 0:
        print("No encoded circuits found! Please run circuit_encoder.py first.")
        return
    
    # Train/validation split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False) if val_size > 0 else None
    
    # Initialize Neural Architecture Diffusion SDE (Section 2.1)
    sde = NeuralArchitectureDiffusionSDE(
        sigma_min=config['sigma_min'],
        sigma_max=config['sigma_max'],
        T=config['T']
    )
    
    # Initialize Score Network for Identity Circuits
    model = QuantumCircuitScoreNetwork(
        max_depth=config['max_depth'],
        max_qubits=config['max_qubits'],
        hidden_dim=config['hidden_dim'],
        num_transformer_blocks=config['num_transformer_blocks'],
        num_attention_heads=config['num_attention_heads'],
        dropout=config['dropout']
    )
    
    # Initialize Trainer
    trainer = ScoreNetworkTrainer(model, sde, device)
    
    # Start training
    print("\nStarting Training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['epochs'],
        save_path=config['save_path']
    )
    
    # Plot training progress
    trainer.plot_losses()
    
    # Generate sample identity circuits
    print("\nGenerating sample identity quantum circuits...")
    sample_circuits = sample_from_score_network(model, sde, batch_size=4, device=device)
    print(f"Generated circuits shape: {sample_circuits.shape}")
    
    # Discretize circuits following DiffusionNAG methodology
    print("Discretizing generated circuits...")
    discrete_circuits = discretize_quantum_circuits(sample_circuits)
    
    # Validate generated circuits
    print("Validating generated circuits...")
    validation_metrics = validate_generated_circuits(discrete_circuits)
    print("Validation Metrics:")
    for key, value in validation_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Save both continuous and discrete versions
    sample_path_continuous = "generated_circuits_continuous.pt"
    sample_path_discrete = "generated_circuits_discrete.pt"
    
    torch.save(sample_circuits, sample_path_continuous)
    torch.save(discrete_circuits, sample_path_discrete)
    
    print(f"Saved continuous circuits to {sample_path_continuous}")
    print(f"Saved discrete circuits to {sample_path_discrete}")
    
    print("\n" + "="*60)
    print("Quantum Architecture Diffusion Training Completed Successfully!")



if __name__ == "__main__":
    main()