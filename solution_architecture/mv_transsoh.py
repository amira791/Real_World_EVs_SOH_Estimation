# ============================================================
# MV-TransSOH: Multi-View Temporal Transformer for SOH
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ------------------------------------------------------------
# 1. Data Preprocessing Helper
# ------------------------------------------------------------
# ------------------------------------------------------------
# 1. Data Preprocessing Helper
# ------------------------------------------------------------
def preprocess_window(curr_seq, temp_seq, duration):
    """
    curr_seq: (50,) numpy array of current in Amps
    temp_seq: (50,) numpy array of temperature in Celsius
    duration: scalar seconds
    Returns: (5, 50) tensor [Current, Temp, Norm_Q, V_shape, Mask]
    """
    # Ensure inputs are float32
    curr_seq = torch.tensor(curr_seq, dtype=torch.float32)
    temp_seq = torch.tensor(temp_seq, dtype=torch.float32)
    duration = float(duration)
    
    # 1. Cumulative Charge (Safe: Normalized to 0-1 shape)
    # Build proper time axis for the 50 points
    t_seq = torch.linspace(0, duration, 50)
    
    # Trapezoidal integration (physically correct)
    q_cum = torch.zeros_like(curr_seq)
    for i in range(1, 50):
        area = (torch.abs(curr_seq[i]) + torch.abs(curr_seq[i-1])) / 2.0 * (t_seq[i] - t_seq[i-1])
        q_cum[i] = q_cum[i-1] + area
    
    q_norm = q_cum / (q_cum[-1] + 1e-8) if q_cum[-1] > 0 else torch.zeros(50)
    
    # 2. Voltage Shape (0 to 1 grid)
    v_shape = torch.linspace(0, 1, 50)
    
    # 3. Validity Mask (all ones, assuming valid data)
    mask = torch.ones(50)
    
    # Stack into (5, 50) -> [Current, Temp, Norm Q, V_shape, Mask]
    v_axis_curves = torch.stack([curr_seq, temp_seq, q_norm, v_shape, mask], dim=0)
    
    return v_axis_curves

# ------------------------------------------------------------
# 2. The Architecture Blocks
# ------------------------------------------------------------
class VAxisCNN(nn.Module):
    """Block A: 1D CNN for Voltage-axis curves."""
    def __init__(self, in_channels=5, out_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2), # 50 -> 25
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2), # 25 -> 12
            nn.Conv1d(64, out_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # Global Average Pooling
        )
        
    def forward(self, x):
        # x shape: (Batch, 5, 50)
        out = self.conv(x) # (Batch, 64, 1)
        return out.squeeze(-1) # (Batch, 64)

class CellSetEncoder(nn.Module):
    """Block B: Permutation-invariant Set Encoder for 96 cells."""
    def __init__(self, in_dim=96, hidden_dim=64, out_dim=32):
        super().__init__()
        self.per_cell_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        # We output both a pooled context (p_e) and individual cell scores (c_i)
        self.cell_score = nn.Linear(out_dim, 1)

    def forward(self, x):
        # x shape: (Batch, 96)
        # Center the cells by subtracting the median
        median = x.median(dim=1, keepdim=True)[0]
        x_centered = x - median
        
        # Reshape to (Batch, 96, 1) to apply MLP to each cell
        x_expanded = x_centered.unsqueeze(-1)
        
        # Per-cell features: (Batch, 96, 32)
        cell_features = self.per_cell_mlp(x_expanded)
        
        # Pool across all 96 cells (Max pooling for permutation invariance)
        p_e, _ = torch.max(cell_features, dim=1) # (Batch, 32)
        
        # Individual cell scores (Batch, 96)
        c_i = self.cell_score(cell_features).squeeze(-1)
        
        return p_e, c_i

class TokenAttentionFusion(nn.Module):
    """Block C: Fuses CNN, Cells, and Scalars via Multi-Head Attention."""
    def __init__(self, cnn_dim=64, cell_dim=32, scalar_dim=5, embed_dim=64):
        super().__init__()
        # Project everything to embed_dim
        self.proj_cnn = nn.Linear(cnn_dim, embed_dim)
        self.proj_cell = nn.Linear(cell_dim, embed_dim)
        self.proj_scalar = nn.Linear(scalar_dim, embed_dim)
        
        # Learnable [CLS] token to aggregate
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 2-layer Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
    def forward(self, s_e, p_e, scalars):
        # s_e: (Batch, 64), p_e: (Batch, 32), scalars: (Batch, 5)
        t_cnn = self.proj_cnn(s_e).unsqueeze(1)      # (Batch, 1, 64)
        t_cell = self.proj_cell(p_e).unsqueeze(1)    # (Batch, 1, 64)
        t_scalar = self.proj_scalar(scalars).unsqueeze(1) # (Batch, 1, 64)
        
        # Expand CLS token to batch size
        cls = self.cls_token.expand(s_e.size(0), -1, -1) # (Batch, 1, 64)
        
        # Concat tokens: [CLS, CNN, Cell, Scalar]
        tokens = torch.cat([cls, t_cnn, t_cell, t_scalar], dim=1) # (Batch, 4, 64)
        
        out = self.transformer(tokens)
        
        # Return the CLS token output as the fused context z_e
        return out[:, 0, :] # (Batch, 64)

class CausalTemporalTransformer(nn.Module):
    """Block D: Looks at a sequence of fused episodes over time."""
    def __init__(self, embed_dim=64, nhead=4, num_layers=2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, batch_first=True
        )
        # We use standard TransformerEncoder but enforce causal masking
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, z_seq):
        # z_seq: (Batch, Seq_Len, Embed_Dim) - e.g., (32, 256, 64)
        seq_len = z_seq.size(1)
        
        # Create causal mask (upper triangular matrix)
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(z_seq.device)
        
        out = self.transformer(z_seq, mask=mask)
        return out # (Batch, Seq_Len, 64)

# ------------------------------------------------------------
# 3. Full MV-TransSOH Model
# ------------------------------------------------------------
class MVTransSOH(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = VAxisCNN()
        self.cell_encoder = CellSetEncoder()
        self.fusion = TokenAttentionFusion()
        self.temporal = CausalTemporalTransformer()
        
        # Output Heads
        self.head_mu = nn.Linear(64, 1)      # SOH Mean (Sigmoid)
        self.head_logvar = nn.Linear(64, 1)  # SOH Log-Variance
        self.head_aux = nn.Linear(64, 1)     # Aux: Next Delta SOH

    def forward(self, v_curves, cell_voltages, scalars, z_history):
        """
        v_curves: (Batch, 5, 50)
        cell_voltages: (Batch, 96)
        scalars: (Batch, 5)
        z_history: (Batch, Seq_Len, 64) - past fused episodes
        """
        # 1. Extract current episode features
        s_e = self.cnn(v_curves)                 # (Batch, 64)
        p_e, c_i = self.cell_encoder(cell_voltages) # (Batch, 32), (Batch, 96)
        
        # 2. Fuse current episode
        z_e = self.fusion(s_e, p_e, scalars)     # (Batch, 64)
        
        # 3. Append z_e to the historical sequence
        # z_history has shape (Batch, Seq_Len, 64). We concat along Seq_Len
        z_full_seq = torch.cat([z_history, z_e.unsqueeze(1)], dim=1) # (Batch, Seq_Len+1, 64)
        
        # 4. Temporal processing
        temporal_out = self.temporal(z_full_seq) # (Batch, Seq_Len+1, 64)
        
        # We take the output at the very last time step (the current episode)
        h_t = temporal_out[:, -1, :]             # (Batch, 64)
        
        # 5. Outputs
        mu = torch.sigmoid(self.head_mu(h_t)).squeeze(-1)       # (Batch,)
        logvar = self.head_logvar(h_t).squeeze(-1)              # (Batch,)
        aux_delta = self.head_aux(h_t).squeeze(-1)              # (Batch,)
        
        return mu, logvar, aux_delta, c_i

# ------------------------------------------------------------
# 4. Loss Function (Gaussian NLL + Aux MSE)
# ------------------------------------------------------------
def mv_transsoh_loss(mu, logvar, aux_delta, target_soh, target_next_delta, lambda_aux=0.1):
    # 1. Gaussian Negative Log-Likelihood for SOH
    # NLL = 0.5 * (logvar + (target - mu)^2 / exp(logvar))
    precision = torch.exp(-logvar)
    nll_loss = 0.5 * (logvar + (target_soh - mu)**2 * precision)
    nll_loss = nll_loss.mean()
    
    # 2. MSE for Auxiliary Next Delta SOH
    aux_loss = F.mse_loss(aux_delta, target_next_delta)
    
    # Total Loss
    total_loss = nll_loss + (lambda_aux * aux_loss)
    return total_loss, nll_loss, aux_loss

# ------------------------------------------------------------
# 5. Dummy Data Test
# ------------------------------------------------------------
if __name__ == "__main__":
    print("Initializing MV-TransSOH...")
    model = MVTransSOH()
    
    # Create dummy batch
    batch_size = 32
    seq_len = 10 # A vehicle with 10 past episodes
    v_curves = torch.randn(batch_size, 5, 50)        # (Batch, 5, 50)
    cell_voltages = torch.randn(batch_size, 96)      # (Batch, 96)
    scalars = torch.randn(batch_size, 5)             # (Batch, 5)
    z_history = torch.randn(batch_size, seq_len, 64) # (Batch, 10, 64)
    
    target_soh = torch.rand(batch_size) * 0.3 + 0.7  # SOH between 70% and 100%
    target_next_delta = torch.randn(batch_size) * 0.01 # Small changes
    
    # Forward pass
    mu, logvar, aux_delta, c_i = model(v_curves, cell_voltages, scalars, z_history)
    
    print("\n--- OUTPUT SHAPES ---")
    print(f"SOH Predicted (mu): {mu.shape}")         # Should be (32,)
    print(f"Variance (logvar):  {logvar.shape}")     # Should be (32,)
    print(f"Aux Delta SOH:      {aux_delta.shape}")  # Should be (32,)
    print(f"Cell Scores:        {c_i.shape}")        # Should be (32, 96)
    
    # Compute loss
    total_loss, nll_loss, aux_loss = mv_transsoh_loss(mu, logvar, aux_delta, target_soh, target_next_delta)
    print("\n--- LOSS VALUES ---")
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"NLL Loss:   {nll_loss.item():.4f}")
    print(f"Aux Loss:   {aux_loss.item():.4f}")