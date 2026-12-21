    def forward(self, query, key, value, mask=None, rope=None):
        Q = self._split_heads(self.q_proj(query))     # (B, h, T, d_head)
        K = self._split_heads(self.k_proj(key))
        V = self._split_heads(self.v_proj(value))
        if rope is not None:                          # NEW: rotate q and k (never v) by position
            Q, K = rope(Q, K)
        attn_output, attention_weights = self.attention(Q, K, V, mask)
        output = self.out_proj(self._combine_heads(attn_output))
        return output, attention_weights
