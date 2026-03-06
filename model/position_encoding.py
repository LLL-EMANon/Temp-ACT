import math
import torch
from torch import nn


class PositionalEncoding1D(nn.Module):
    """
    Sinusoidal positional encoding for inputs shaped [B, T, D].
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # pe: [max_len, d_model]
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # no grad & follows .to(device)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """
        x: [B, T, D]
        offset: starting index in the positional table (useful for generation)
        """
        B, T, D = x.shape
        if D != self.d_model:
            raise ValueError(f"d_model mismatch: expected {self.d_model}, got {D}")
        if offset + T > self.pe.size(0):
            raise ValueError(f"Sequence length {offset + T} exceeds max_len {self.pe.size(0)}. "
                             f"Increase max_len or call extend_pe().")

        pe_slice = self.pe[offset: offset + T, :].to(dtype=x.dtype, device=x.device)  # [T, D]
        x = x + pe_slice.unsqueeze(0)  # [1, T, D] -> broadcast over batch
        return self.dropout(x)

    @torch.no_grad()
    def extend_pe(self, new_max_len: int):
        """Extend cached table if you need longer sequences."""
        if new_max_len <= self.pe.size(0):
            return
        device, dtype = self.pe.device, self.pe.dtype
        position = torch.arange(new_max_len, device=device, dtype=dtype).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device, dtype=dtype)
                             * (-math.log(10000.0) / self.d_model))
        pe = torch.zeros(new_max_len, self.d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe  # replace buffer content
