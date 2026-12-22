"""
Attention Mechanisms for Transformer Models

Required baseline scope in this file:
1. Scaled Dot-Product Attention
2. Multi-Head Attention (MHA)
3. Causal and padding masks

Optional extension in this file:
4. Grouped Query Attention (GQA)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .normalization import RMSNorm  # QWEN: used by QK-norm


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.

    The attention mechanism computes:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    where:
        Q: Query matrix of shape (batch_size, num_heads, seq_len, head_dim)
        K: Key matrix of shape (batch_size, num_heads, seq_len, head_dim)
        V: Value matrix of shape (batch_size, num_heads, seq_len, head_dim)
        d_k: Dimension of the key vectors (head_dim)

    Args:
        dropout: Dropout probability applied to attention weights
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.

        Args:
            query: Query tensor of shape (batch_size, num_heads, seq_len_q, head_dim)
            key: Key tensor of shape (batch_size, num_heads, seq_len_k, head_dim)
            value: Value tensor of shape (batch_size, num_heads, seq_len_v, head_dim)
            mask: Optional mask tensor of shape (batch_size, 1, seq_len_q, seq_len_k)
                  or (batch_size, num_heads, seq_len_q, seq_len_k)
                  In the released baseline path, masks use 1 for valid positions
                  and 0 for masked positions.

        Returns:
            output: Attention output of shape (batch_size, num_heads, seq_len_q, head_dim)
            attention_weights: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        # TODO: Get the dimension of the key vectors (head_dim)
        # Hint: Use query.size(-1) or key.size(-1)
        d_k = query.size(-1)  # STUDENT TODO

        # TODO: Compute attention scores
        # Formula: scores = (Q @ K^T) / sqrt(d_k)
        # Hint: Use torch.matmul() and transpose the last two dimensions of key
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)  # STUDENT TODO

        # TODO: Apply mask if provided
        # Hint: Use scores.masked_fill(mask == 0, float('-inf'))
        # This sets masked positions to -inf so they become 0 after softmax
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))  # STUDENT TODO

        # TODO: Apply softmax to get attention weights
        # Hint: Apply softmax along the last dimension (dim=-1)
        attention_weights = F.softmax(scores, dim=-1)  # STUDENT TODO

        # TODO: Apply dropout to attention weights
        attention_weights = self.dropout(attention_weights)  # STUDENT TODO

        # TODO: Compute the weighted sum of values
        # Formula: output = attention_weights @ V
        output = torch.matmul(attention_weights, value)  # STUDENT TODO

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.

    Multi-head attention allows the model to jointly attend to information from different
    representation subspaces at different positions.

    The mechanism works as follows:
    1. Project input to Q, K, V using learned linear transformations
    2. Split Q, K, V into multiple heads
    3. Apply scaled dot-product attention for each head in parallel
    4. Concatenate the outputs from all heads
    5. Apply a final linear projection

    Args:
        d_model: Dimension of the model (embedding dimension)
        num_heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Linear projections for Q, K, V
        # TODO: Create linear layers for query, key, and value projections
        # Each should project from d_model to d_model dimensions
        self.q_proj = nn.Linear(d_model, d_model)  # STUDENT TODO
        self.k_proj = nn.Linear(d_model, d_model)  # STUDENT TODO
        self.v_proj = nn.Linear(d_model, d_model)  # STUDENT TODO

        # Output projection
        # TODO: Create a linear layer to project concatenated heads back to d_model
        self.out_proj = nn.Linear(d_model, d_model)  # STUDENT TODO

        # Attention mechanism
        self.attention = ScaledDotProductAttention(dropout)

        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, head_dim) and transpose.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, d_model = x.size()

        # TODO: Reshape x to (batch_size, seq_len, num_heads, head_dim)
        # Hint: Use x.view()
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)  # STUDENT TODO

        # TODO: Transpose to (batch_size, num_heads, seq_len, head_dim)
        # Hint: Use x.transpose(1, 2)
        x = x.transpose(1, 2)  # STUDENT TODO

        return x

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads back into a single dimension.

        Args:
            x: Input tensor of shape (batch_size, num_heads, seq_len, head_dim)

        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, num_heads, seq_len, head_dim = x.size()

        # TODO: Transpose to (batch_size, seq_len, num_heads, head_dim)
        x = x.transpose(1, 2)  # STUDENT TODO

        # TODO: Reshape to (batch_size, seq_len, d_model)
        # Hint: Use x.contiguous().view()
        x = x.contiguous().view(batch_size, seq_len, self.d_model)  # STUDENT TODO

        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
        start_pos: int = 0,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        """
        Forward pass of multi-head attention.

        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor
            rope: Optional RotaryPositionalEmbedding object (from the model). Rotates Q and K.
            start_pos: Absolute position of the first new token (KV cache). 0 normally.
            past_kv: Optional (K, V) saved from earlier steps, each (batch, num_heads, T_past, head_dim)
            use_cache: If True, also return the new (K, V) so the next step can reuse them

        Returns:
            output: Attention output of shape (batch_size, seq_len_q, d_model)
            attention_weights: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k)
            present (only if use_cache): (K, V) for this layer, including the past
        """
        batch_size = query.size(0)

        # TODO: Project query, key, and value
        # Hint: Apply self.q_proj, self.k_proj, self.v_proj
        Q = self.q_proj(query)  # STUDENT TODO
        K = self.k_proj(key)  # STUDENT TODO
        V = self.v_proj(value)  # STUDENT TODO

        # TODO: Split into multiple heads
        # Hint: Use self._split_heads()
        Q = self._split_heads(Q)  # STUDENT TODO
        K = self._split_heads(K)  # STUDENT TODO
        V = self._split_heads(V)  # STUDENT TODO

        # FEATURE (RoPE): rotate Q and K by their position. V is never rotated.
        if rope is not None:
            Q, K = rope(Q, K, start_pos)

        # FEATURE (KV cache): put the saved K, V from earlier tokens in front of the new ones
        if past_kv is not None:
            K = torch.cat([past_kv[0], K], dim=2)  # (B, h, T_past + T_new, head_dim)
            V = torch.cat([past_kv[1], V], dim=2)

        # TODO: Apply attention
        # Hint: Use self.attention()
        attn_output, attention_weights = self.attention(Q, K, V, mask)  # STUDENT TODO

        # TODO: Combine heads
        # Hint: Use self._combine_heads()
        attn_output = self._combine_heads(attn_output)  # STUDENT TODO

        # TODO: Apply output projection
        # Hint: Use self.out_proj()
        output = self.out_proj(attn_output)  # STUDENT TODO

        if use_cache:
            return output, attention_weights, (K, V)  # FEATURE: (K, V) = the grown cache for this layer
        return output, attention_weights


class GroupedQueryAttention(nn.Module):
    """
    OPTIONAL EXTENSION.

    Grouped Query Attention (GQA) mechanism.

    GQA is a more memory-efficient variant of multi-head attention that reduces the number
    of key-value heads while maintaining the same number of query heads. This reduces the
    KV cache size during inference, making it more efficient for deployment.

    In standard MHA: num_kv_heads = num_heads
    In GQA: num_kv_heads < num_heads (typically num_heads // 2 or num_heads // 4)
    In MQA (Multi-Query Attention): num_kv_heads = 1

    Each KV head is shared across multiple query heads.

    Args:
        d_model: Dimension of the model (embedding dimension)
        num_heads: Number of query heads
        num_kv_heads: Number of key-value heads (must divide num_heads evenly)
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.1,
        qk_norm: bool = False,  # QWEN
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads

        # Linear projections
        # TODO: Create query projection (d_model -> d_model)
        self.q_proj = nn.Linear(d_model, d_model)  # FEATURE: num_heads * head_dim = d_model

        # TODO: Create key projection (d_model -> num_kv_heads * head_dim)
        # Note: KV heads have reduced dimension compared to query heads
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)  # FEATURE: smaller than q_proj

        # TODO: Create value projection (d_model -> num_kv_heads * head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)

        # TODO: Create output projection
        self.out_proj = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

        # QWEN: QK-norm. One RMSNorm of size head_dim (128) for q, one for k, shared by all heads.
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def _split_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, head_dim) and transpose.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads * head_dim)
            num_heads: Number of heads to split into

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, num_heads, self.head_dim)
        x = x.transpose(1, 2)
        return x

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeat key or value heads to match the number of query heads.

        This is the key operation that makes GQA work: each KV head is repeated
        to be used by multiple query heads.

        Args:
            x: Input tensor of shape (batch_size, num_kv_heads, seq_len, head_dim)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, num_kv_heads, seq_len, head_dim = x.size()

        if self.num_queries_per_kv == 1:
            return x

        # TODO: Repeat each KV head num_queries_per_kv times
        # Hint: Use x.unsqueeze(2) to add a dimension, then repeat_interleave
        # Shape progression:
        # (batch, num_kv_heads, seq_len, head_dim)
        # -> (batch, num_kv_heads, 1, seq_len, head_dim)
        # -> (batch, num_kv_heads, num_queries_per_kv, seq_len, head_dim)
        # -> (batch, num_heads, seq_len, head_dim)
        x = x.unsqueeze(2)  # FEATURE: (B, h_kv, 1, T, d)
        x = x.expand(batch_size, num_kv_heads, self.num_queries_per_kv, seq_len, head_dim)  # (B, h_kv, g, T, d), no copy yet
        x = x.reshape(batch_size, num_kv_heads * self.num_queries_per_kv, seq_len, head_dim)  # (B, h_q, T, d)
        # KV head j now serves query heads j*g .. j*g+g-1   (g = num_queries_per_kv)

        return x

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Combine heads back into a single dimension."""
        batch_size, num_heads, seq_len, head_dim = x.size()
        x = x.transpose(1, 2)
        x = x.contiguous().view(batch_size, seq_len, self.d_model)
        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
        start_pos: int = 0,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        """
        Forward pass of grouped query attention.

        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor
            rope, start_pos, past_kv, use_cache: same as in MultiHeadAttention.forward

        Returns:
            output: Attention output of shape (batch_size, seq_len_q, d_model)
            attention_weights: Attention weights
            present (only if use_cache): (K, V) with num_kv_heads heads
        """
        # TODO: Project query, key, and value
        Q = self.q_proj(query)  # FEATURE: (B, T, d_model)
        K = self.k_proj(key)    # (B, T, num_kv_heads * head_dim)
        V = self.v_proj(value)

        # TODO: Split into heads
        # Note: Q has num_heads, but K and V have num_kv_heads
        Q = self._split_heads(Q, self.num_heads)     # (B, h_q,  T, head_dim)
        K = self._split_heads(K, self.num_kv_heads)  # (B, h_kv, T, head_dim)
        V = self._split_heads(V, self.num_kv_heads)

        # QWEN: QK-norm, after the split and BEFORE RoPE. Normalizes the last dim (head_dim). V is not normed.
        if self.qk_norm:
            Q = self.q_norm(Q)  # (B, h_q,  T, head_dim), same shape
            K = self.k_norm(K)  # (B, h_kv, T, head_dim)

        # FEATURE (RoPE): works per head, so h_q != h_kv is fine
        if rope is not None:
            Q, K = rope(Q, K, start_pos)

        # FEATURE (KV cache): put the saved K, V in front of the new ones
        if past_kv is not None:
            K = torch.cat([past_kv[0], K], dim=2)
            V = torch.cat([past_kv[1], V], dim=2)
        present = (K, V)  # cache only h_kv heads, BEFORE repeating: that is GQA's memory saving

        # TODO: Repeat K and V to match the number of query heads
        # Hint: Use self._repeat_kv()
        K = self._repeat_kv(K)  # (B, h_q, T, head_dim)
        V = self._repeat_kv(V)

        # TODO: Apply attention (same as MHA after repeating KV)
        attn_output, attention_weights = self.attention(Q, K, V, mask)

        # TODO: Combine heads and apply output projection
        attn_output = self._combine_heads(attn_output)  # (B, T, d_model)
        output = self.out_proj(attn_output)

        if use_cache:
            return output, attention_weights, present
        return output, attention_weights


# Helper function to create causal mask
def create_causal_mask(seq_len: int, device: torch.device, past_len: int = 0) -> torch.Tensor:
    """
    Create a causal (lower triangular) mask for autoregressive attention.

    The mask ensures that position i can only attend to positions <= i.

    Args:
        seq_len: Sequence length (new tokens)
        device: Device to create the mask on
        past_len: Tokens already in the KV cache (0 without a cache).
                  New token i sits at position past_len + i, so it may see
                  every cached token plus new tokens <= i.

    Returns:
        Mask tensor of shape (1, 1, seq_len, past_len + seq_len) with 1s where attending is allowed
    """
    # TODO: Create a lower triangular matrix of ones
    # Hint: Use torch.tril(torch.ones(...))
    mask = torch.tril(torch.ones((seq_len, past_len + seq_len), device=device), diagonal=past_len)  # STUDENT TODO  # FEATURE: past_len added for the KV cache (past_len = 0 gives the old square mask)

    # TODO: Reshape to (1, 1, seq_len, seq_len) for broadcasting
    mask = mask.view(1, 1, seq_len, past_len + seq_len)# mask.unsqueeze(0).unsqueeze(0)  # STUDENT TODO

    return mask


# Helper function to create padding mask
def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create a padding mask from a sequence with padding tokens.

    Args:
        seq: Input sequence of shape (batch_size, seq_len) with token indices
        pad_idx: Index of the padding token

    Returns:
        Mask tensor of shape (batch_size, 1, 1, seq_len) with 1s for real tokens and 0s for padding
    """
    # TODO: Create mask where padding tokens are 0 and real tokens are 1
    # Hint: Use (seq != pad_idx)
    mask = (seq != pad_idx).int()  # STUDENT TODO

    # TODO: Reshape to (batch_size, 1, 1, seq_len) for broadcasting
    mask = mask.view(seq.size(0), 1, 1, seq.size(1))  # STUDENT TODO

    return mask
