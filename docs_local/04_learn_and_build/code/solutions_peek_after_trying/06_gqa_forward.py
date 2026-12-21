    def forward(self, query, key, value, mask=None, rope=None, start_pos=0,
                past_kv=None, use_cache=False):
        Q = self._split_heads(self.q_proj(query), self.num_heads)
        K = self._split_heads(self.k_proj(key), self.num_kv_heads)
        V = self._split_heads(self.v_proj(value), self.num_kv_heads)
        if rope is not None:
            Q, K = rope(Q, K, start_pos)
        if past_kv is not None:
            K = torch.cat([past_kv[0], K], dim=2)
            V = torch.cat([past_kv[1], V], dim=2)
        present = (K, V)                 # cache the h_kv heads, BEFORE repeating: that's GQA's saving
        attn_output, attention_weights = self.attention(Q, self._repeat_kv(K), self._repeat_kv(V), mask)
        output = self.out_proj(self._combine_heads(attn_output))
        if use_cache:
            return output, attention_weights, present
        return output, attention_weights
