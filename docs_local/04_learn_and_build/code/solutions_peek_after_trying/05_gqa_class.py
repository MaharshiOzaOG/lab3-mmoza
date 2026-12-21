class GroupedQueryAttention(nn.Module):
    """GQA: num_heads query heads share num_kv_heads K/V heads (groups of num_heads // num_kv_heads)."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, d_model)                          # h_q  * d_head
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)     # h_kv * d_head  (smaller)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x, num_heads):
        b, t, _ = x.size()
        return x.view(b, t, num_heads, self.head_dim).transpose(1, 2)

    def _repeat_kv(self, x):
        """(B, h_kv, T, d) -> (B, h_q, T, d): KV head j serves query heads j*g .. j*g+g-1."""
        if self.num_queries_per_kv == 1:
            return x
        b, h_kv, t, d = x.size()
        x = x.unsqueeze(2).expand(b, h_kv, self.num_queries_per_kv, t, d)   # a view: no copy yet
        return x.reshape(b, h_kv * self.num_queries_per_kv, t, d)

    def _combine_heads(self, x):
        b, h, t, d = x.size()
        return x.transpose(1, 2).contiguous().view(b, t, self.d_model)

    def forward(self, query, key, value, mask=None, rope=None):
        Q = self._split_heads(self.q_proj(query), self.num_heads)       # (B, h_q,  T, d)
        K = self._split_heads(self.k_proj(key), self.num_kv_heads)      # (B, h_kv, T, d)
        V = self._split_heads(self.v_proj(value), self.num_kv_heads)
        if rope is not None:
            Q, K = rope(Q, K)            # RoPE works per head, so h_q != h_kv is fine
        K = self._repeat_kv(K)           # (B, h_q, T, d)
        V = self._repeat_kv(V)
        attn_output, attention_weights = self.attention(Q, K, V, mask)
        output = self.out_proj(self._combine_heads(attn_output))
        return output, attention_weights
