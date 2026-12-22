class RotaryPositionalEmbedding(nn.Module):
    """RoPE: rotate each (i, i+dim/2) pair of q and k by angle  pos * theta_i."""

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.base = base
        # theta_i = base^(-2i/dim), i = 0 .. dim/2-1   -> fast angles first, slow angles last
        inv_freq = base ** (-torch.arange(0, dim, 2).float() / dim)        # (dim/2,)
        self.register_buffer("inv_freq", inv_freq)
        self._set_cos_sin_cache(max_len)

    def _set_cos_sin_cache(self, seq_len: int):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)          # (seq_len, dim/2): angle = pos * theta_i
        emb = torch.cat([freqs, freqs], dim=-1)        # (seq_len, dim): dim i and i+dim/2 share an angle
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)            # (a, b) -> (-b, a): a 90-degree turn

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0):
        """q, k: (B, heads, T, dim). start_pos = how many tokens came before (KV cache)."""
        seq_len = q.shape[2]
        end = start_pos + seq_len
        if end > self.max_seq_len_cached:
            self._set_cos_sin_cache(end)
        cos = self.cos_cached[start_pos:end].view(1, 1, seq_len, self.dim)
        sin = self.sin_cached[start_pos:end].view(1, 1, seq_len, self.dim)
        q_embed = q * cos + self._rotate_half(q) * sin
        k_embed = k * cos + self._rotate_half(k) * sin
        return q_embed, k_embed
