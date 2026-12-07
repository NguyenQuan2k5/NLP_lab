import math
import torch
import torch.nn as nn


def compute_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Compute sinusoidal positional encoding matrix of shape (max_len, d_model)."""
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    if d_model % 2 == 1:
        pe[:, 1::2] = torch.cos(position * div_term[:-1])
    else:
        pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class PositionalEncoding(nn.Module):
    """Adds sinusoidal positional encoding to token embeddings."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        pe = compute_positional_encoding(max_len, d_model).unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input embeddings of shape (B, T, d_model)
        Returns:
            Tensor of shape (B, T, d_model) with positional encoding added.
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


if __name__ == "__main__":
    pe_small = compute_positional_encoding(max_len=3, d_model=4)
    print("Sinusoidal Positional Encoding (d_model=4, pos=0,1,2):")
    for pos in range(3):
        vals = [round(v, 6) for v in pe_small[pos].tolist()]
        print(f"  pos={pos}: {vals}")
