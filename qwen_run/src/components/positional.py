"""
Positional Encoding for Transformer Models

Required baseline scope in this file:
1. Sinusoidal positional encoding

Optional extension in this file:
2. Rotary Position Embedding (RoPE)
3. Learned positional embeddings

Positional encodings are crucial for transformers because the attention mechanism
itself is permutation-invariant and doesn't have a notion of token order.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding from "Attention is All You Need".

    This encoding uses sine and cosine functions of different frequencies to encode
    position information. The encoding is deterministic and doesn't require learning.

    For position pos and dimension i:
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Properties:
    - Each dimension corresponds to a sinusoid with wavelength forming a geometric progression
    - The model can easily learn to attend to relative positions
    - Works well for sequences of varying lengths

    Args:
        d_model: Dimension of the model (embedding dimension)
        max_len: Maximum sequence length to pre-compute encodings for
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)  # [study] no weights, so no matrix (unlike nn.Embedding): it only stores the probability (0.1). Later, in training only, it randomly zeroes ~10% of the numbers passing through
        self.d_model = d_model

        # Create a matrix of shape (max_len, d_model) to store positional encodings
        pe = torch.zeros(max_len, d_model)

        # TODO: Create position indices [0, 1, 2, ..., max_len-1]
        # Hint: Use torch.arange() and unsqueeze to shape (max_len, 1)
        position = torch.arange(max_len).unsqueeze(1)  # STUDENT TODO  # [study] unsqueeze(1) adds a size-1 axis at index 1: shape (512,) → (512, 1), a column

        # TODO: Create the division term for the sinusoidal functions
        # Formula: div_term = 10000^(2i/d_model) for i in [0, d_model/2)
        # Hint: Use torch.arange(0, d_model, 2) to get even indices
        # Then compute: exp(-log(10000.0) * arange / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # STUDENT TODO  # [study] div_term[i] = exp(2i · (−ln 10000 / d_model)) = 1 / 10000^(2i/d_model), for i = 0..191 (shape (192,), d_model = 384)
                                                                                    # [study] for (pos = 0; pos < max_len; pos++)                // pos = row = one token, 0..511  (C++ version of the lines below)
        # TODO: Apply sine to even indices (0, 2, 4, ...)                           # [study]     for (i = 0; i < d_model; i += 2)                  // i = column number: 0, 2, 4 ... 382
        # Formula: PE(pos, 2i) = sin(pos / div_term)                                # [study]         div   = exp(i * (-ln(10000) / d_model));
        # Hint: pe[:, 0::2] selects even columns                                    # [study]         angle = pos * div;
        pe[:, 0::2] = torch.sin(position * div_term)  # STUDENT TODO                # [study]         pe[pos][i]   = sin(angle);                      // sin goes in column i
                                                                                    # [study]         pe[pos][i+1] = cos(angle);                      // cos goes in column i+1 (next block)
        # TODO: Apply cosine to odd indices (1, 3, 5, ...)
        # Formula: PE(pos, 2i+1) = cos(pos / div_term)
        # Hint: pe[:, 1::2] selects odd columns
        pe[:, 1::2] = torch.cos(position * div_term)  # STUDENT TODO

        # TODO: Add batch dimension: (max_len, d_model) -> (1, max_len, d_model)
        pe = pe.unsqueeze(0)  # STUDENT TODO

        # Register as buffer (not a parameter, but should be saved with the model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            start_pos: Position of the first token in x. 0 normally; with the KV cache
                       the new token sits at position start_pos, not 0.

        Returns:
            Tensor of shape (batch_size, seq_len, d_model) with positional encoding added
        """
        # TODO: Add positional encoding to input
        # Hint: self.pe[:, :x.size(1)] selects the encodings for the current sequence length
        # The positional encoding should be added to x
        x = x + self.pe[:, start_pos:start_pos + x.size(1)]  # STUDENT TODO  # FEATURE: start_pos added for the KV cache

        return self.dropout(x)


class RotaryPositionalEmbedding(nn.Module):
    """
    OPTIONAL EXTENSION.

    Rotary Position Embedding (RoPE) from "RoFormer: Enhanced Transformer with Rotary Position Embedding".

    RoPE encodes position information by rotating the query and key representations using
    a rotation matrix. This approach has several advantages:
    - Naturally encodes relative position information
    - Decays with increasing relative distance
    - Can extrapolate to longer sequences than seen during training

    The rotation is applied in the complex plane. For each pair of dimensions (2i, 2i+1),
    we treat them as a complex number and rotate by an angle that depends on the position.

    For position m and dimension pair (2i, 2i+1):
        θ_i = 10000^(-2i/d)
        Rotation angle = m * θ_i

    Args:
        dim: Dimension of each attention head
        max_len: Maximum sequence length
        base: Base for the geometric progression (default: 10000)
    """

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.base = base

        # TODO: Compute inverse frequencies (θ values)
        # Formula: θ_i = base^(-2i/dim) for i in [0, dim/2)
        # Hint: Use torch.arange(0, dim, 2) to get even indices
        # Then compute: base ** (-torch.arange(0, dim, 2).float() / dim)
        inv_freq = base ** (-torch.arange(0, dim, 2).float() / dim)  # FEATURE: shape (dim/2,); fast angles first, slow angles last

        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute rotation matrices for efficiency
        self._set_cos_sin_cache(max_len)

    def _set_cos_sin_cache(self, seq_len: int):
        """
        Pre-compute cos and sin values for all positions up to seq_len.

        Args:
            seq_len: Sequence length to cache
        """
        self.max_seq_len_cached = seq_len

        # TODO: Create position indices [0, 1, 2, ..., seq_len-1]
        # Hint: Use torch.arange()
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)  # FEATURE: positions 0 .. seq_len-1

        # TODO: Compute frequencies for each position
        # Formula: freqs = outer_product(t, inv_freq)
        # Hint: Use torch.outer() or einsum('i,j->ij', t, self.inv_freq)
        # Result shape: (seq_len, dim/2)
        freqs = torch.outer(t, self.inv_freq)  # FEATURE: (seq_len, dim/2), angle = position * theta_i

        # TODO: Concatenate frequencies to match the full dimension
        # We need to repeat each frequency for the pair of dimensions it affects
        # Hint: Use torch.cat([freqs, freqs], dim=-1)
        # Result shape: (seq_len, dim)
        emb = torch.cat([freqs, freqs], dim=-1)  # FEATURE: (seq_len, dim), column i and i+dim/2 share an angle

        # TODO: Compute cos and sin of the frequencies
        # These will be used to rotate the query and key vectors
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate half the hidden dimensions of the input.

        This is a helper function for applying the rotation. It rearranges the tensor
        so that when we multiply by sin, we get the imaginary part of the rotation.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Rotated tensor of shape (..., dim)
        """
        # TODO: Split x into two halves along the last dimension
        # Hint: Use torch.chunk(x, 2, dim=-1) or x[..., :x.shape[-1]//2] and x[..., x.shape[-1]//2:]
        x1, x2 = torch.chunk(x, 2, dim=-1)  # FEATURE: first half, second half

        # TODO: Concatenate [-x2, x1]
        # This implements the rotation in the complex plane
        # Hint: Use torch.cat([-x2, x1], dim=-1)
        return torch.cat([-x2, x1], dim=-1)  # FEATURE: (a, b) -> (-b, a), a 90-degree turn

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding to query and key tensors.

        Args:
            q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
            k: Key tensor of shape (batch_size, num_heads, seq_len, head_dim)
            start_pos: How many tokens came before these ones (used by the KV cache).
                       0 for a normal forward pass.

        Returns:
            Tuple of (rotated_q, rotated_k) with the same shapes as inputs
        """
        seq_len = q.shape[2]
        end = start_pos + seq_len  # FEATURE: last absolute position + 1

        # Extend cache if needed
        if end > self.max_seq_len_cached:
            self._set_cos_sin_cache(end)

        # TODO: Get cos and sin values for the current sequence length
        # Hint: Use self.cos_cached[:seq_len] and self.sin_cached[:seq_len]
        cos = self.cos_cached[start_pos:end]  # FEATURE: rows for positions start_pos .. end-1, shape (seq_len, dim)
        sin = self.sin_cached[start_pos:end]

        # TODO: Reshape cos and sin for broadcasting
        # Current shape: (seq_len, dim)
        # Target shape: (1, 1, seq_len, dim) to broadcast with (batch, heads, seq_len, dim)
        # Hint: Use unsqueeze or view
        cos = cos.view(1, 1, seq_len, self.dim)  # FEATURE: (1, 1, seq_len, dim), same for every batch and head
        sin = sin.view(1, 1, seq_len, self.dim)

        # TODO: Apply rotation to query
        # Formula: q_rotated = q * cos + rotate_half(q) * sin
        # This implements: q * e^(i*θ) in the complex plane
        q_embed = q * cos + self._rotate_half(q) * sin  # FEATURE: rotate each pair by its angle

        # TODO: Apply rotation to key
        # Formula: k_rotated = k * cos + rotate_half(k) * sin
        k_embed = k * cos + self._rotate_half(k) * sin

        return q_embed, k_embed


class LearnedPositionalEmbedding(nn.Module):
    """
    OPTIONAL EXTENSION.

    Learned Positional Embedding.

    Instead of using fixed sinusoidal encodings, this approach learns position embeddings
    as parameters during training. This is simpler but requires training data to cover
    the full range of positions.

    Args:
        max_len: Maximum sequence length
        d_model: Dimension of the model
    """

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        # TODO: Create an embedding layer for positions
        # Hint: Use nn.Embedding(max_len, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)  # FEATURE: one trained vector per position

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        Add learned positional embeddings to input.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            start_pos: Position of the first token in x (used by the KV cache)

        Returns:
            Tensor with positional embeddings added
        """
        batch_size, seq_len, d_model = x.size()

        # TODO: Create position indices [0, 1, 2, ..., seq_len-1]
        # Hint: Use torch.arange(seq_len, device=x.device)
        positions = torch.arange(start_pos, start_pos + seq_len, device=x.device)  # FEATURE: (seq_len,)

        # TODO: Get position embeddings and add to input
        # Hint: self.pos_embedding(positions) gives shape (seq_len, d_model)
        # Need to add this to x (broadcasting will handle the batch dimension)
        x = x + self.pos_embedding(positions)  # FEATURE: (B, T, d) + (T, d) -> (B, T, d)

        return x


# Utility function to visualize positional encodings
def visualize_positional_encoding(
    encoding_type: str = "sinusoidal",
    d_model: int = 128,
    max_len: int = 100,
):
    """
    Visualize positional encodings.

    This function is provided for students to understand how different positional
    encodings look. It's not required for the model implementation.

    Args:
        encoding_type: Type of encoding ("sinusoidal" or "learned")
        d_model: Model dimension
        max_len: Maximum sequence length to visualize

    Returns:
        Positional encoding matrix of shape (max_len, d_model)
    """
    import matplotlib.pyplot as plt

    if encoding_type == "sinusoidal":
        pe_module = SinusoidalPositionalEncoding(d_model, max_len)
        # Extract the positional encoding matrix
        pe = pe_module.pe.squeeze(0).numpy()
    else:
        raise ValueError(f"Visualization not implemented for {encoding_type}")

    plt.figure(figsize=(15, 5))
    plt.imshow(pe, cmap="RdBu", aspect="auto")
    plt.xlabel("Dimension")
    plt.ylabel("Position")
    plt.colorbar()
    plt.title(f"{encoding_type.capitalize()} Positional Encoding")
    plt.tight_layout()
    plt.savefig(f"positional_encoding_{encoding_type}.png")
    plt.close()

    return pe
