    def forward(self, query, key, value, mask=None, rope=None, start_pos=0,
                past_kv=None, use_cache=False):
        Q = self._split_heads(self.q_proj(query))     # (B, h, T_new, d_head)  T_new = 1 after step 1
        K = self._split_heads(self.k_proj(key))
        V = self._split_heads(self.v_proj(value))
        if rope is not None:
            Q, K = rope(Q, K, start_pos)              # rotate by ABSOLUTE positions start_pos ..
        if past_kv is not None:                       # NEW: prepend everything computed before
            K = torch.cat([past_kv[0], K], dim=2)     # (B, h, T_past + T_new, d_head)
            V = torch.cat([past_kv[1], V], dim=2)
        attn_output, attention_weights = self.attention(Q, K, V, mask)
        output = self.out_proj(self._combine_heads(attn_output))
        if use_cache:
            return output, attention_weights, (K, V)  # present = the grown cache for this layer
        return output, attention_weights
