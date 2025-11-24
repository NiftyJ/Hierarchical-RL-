import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedResidualNetwork(nn.Module):
    """
    GRN for variable selection and non-linear processing.
    Standard component in modern time-series transformers.
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.elu = nn.ELU()
        self.linear1 = nn.Linear(d_model, d_model * 2)
        self.linear2 = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = self.elu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        gate = torch.sigmoid(self.gate(residual))
        x = x * gate
        return self.norm(residual + x)

class MultiAspectAttention(nn.Module):
    """
    Scaled Dot-Product Attention with causal masking.
    Focuses on temporal dynamics.
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # x: [Batch, Seq_Len, D_Model]
        residual = x
        attn_output, _ = self.mha(x, x, x, attn_mask=mask)
        return self.norm(residual + attn_output)
