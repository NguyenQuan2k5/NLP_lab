import math
import torch
import torch.nn as nn
from positional_encoding import PositionalEncoding


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention implemented from PyTorch primitives."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
        trace_shapes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape

        # Project and reshape to (B, n_heads, T, d_k)
        q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_heads, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # mask: (B, T) with 1 for valid tokens and 0 for padding
            attn_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            scores = scores.masked_fill(attn_mask == 0, -1e9)

        attn_weights = self.softmax(scores)
        attn_weights_drop = self.dropout(attn_weights)

        # Context per head: (B, n_heads, T, d_k) -> concat: (B, T, d_model)
        context = torch.matmul(attn_weights_drop, v)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_o(context)

        if trace_shapes:
            print(f"  X:                {tuple(x.shape)}")
            print(f"  Q:                {tuple(q.shape)}")
            print(f"  K:                {tuple(k.shape)}")
            print(f"  V:                {tuple(v.shape)}")
            print(f"  Attention scores: {tuple(scores.shape)}")
            print(f"  Attention output: {tuple(out.shape)}")

        if return_attention:
            return out, attn_weights
        return out


class PositionWiseFFN(nn.Module):
    """Position-wise Feed-Forward Network: Linear -> ReLU -> Dropout -> Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerBlock(nn.Module):
    """Minimal Transformer Encoder block (Post-LN) built from primitives."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)

        self.ffn = PositionWiseFFN(d_model, d_ff, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
        trace_shapes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_out, attn_weights = self.attn(
                x, mask=mask, return_attention=True, trace_shapes=trace_shapes
            )
        else:
            attn_out = self.attn(
                x, mask=mask, return_attention=False, trace_shapes=trace_shapes
            )

        # Residual + LayerNorm
        x = self.norm1(x + self.dropout1(attn_out))

        # Feed-Forward + Residual + LayerNorm
        ffn_out = self.ffn(x)
        out = self.norm2(x + self.dropout2(ffn_out))

        if trace_shapes:
            print(f"  FFN output:       {tuple(ffn_out.shape)}")
            print(f"  Block output:     {tuple(out.shape)}")

        if return_attention:
            return out, attn_weights
        return out


class TransformerClassifier(nn.Module):
    """Text classification model using Embedding + PositionalEncoding + TransformerBlock(s)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 1,
        num_classes: int = 2,
        max_len: int = 512,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        pooling: str = "mean",
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.use_positional_encoding = use_positional_encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.embed_dropout = nn.Dropout(p=dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.pooling = pooling
        self.pad_idx = pad_idx
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if mask is None:
            mask = (input_ids != self.pad_idx).long()

        x = self.embedding(input_ids)
        if self.use_positional_encoding:
            x = self.pos_encoding(x)
        else:
            x = self.embed_dropout(x)

        attentions = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, mask=mask, return_attention=True)
                attentions.append(attn)
            else:
                x = layer(x, mask=mask, return_attention=False)

        if self.pooling == "cls":
            pooled = x[:, 0, :]
        else:
            # Masked mean pooling over non-padding tokens
            mask_expanded = mask.unsqueeze(-1).float()
            sum_embeddings = torch.sum(x * mask_expanded, dim=1)
            lengths = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled = sum_embeddings / lengths

        logits = self.classifier(pooled)
        if return_attention:
            return logits, attentions
        return logits


if __name__ == "__main__":
    B, T, d_model, n_heads, d_ff = 8, 100, 128, 4, 512
    x = torch.randn(B, T, d_model)
    block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
    print(f"Shape verification (B={B}, T={T}, d_model={d_model}, n_heads={n_heads}, d_k={d_model // n_heads}):")
    out = block(x, trace_shapes=True)
    assert out.shape == (B, T, d_model)
