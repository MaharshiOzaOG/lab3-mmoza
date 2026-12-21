        # __init__ (lines 270-282)
        self.q_proj = ...    # TODO: d_model -> num_heads * head_dim
        self.k_proj = ...    # TODO: d_model -> num_kv_heads * head_dim
        self.v_proj = ...    # TODO
        self.out_proj = ...  # TODO

    def _repeat_kv(self, x):                 # (B, h_kv, T, d) -> (B, h_q, T, d)
        if self.num_queries_per_kv == 1:
            return x
        ...                                  # TODO: KV head j must serve query heads j*g .. j*g+g-1
                                             #       (unsqueeze + expand + reshape, or repeat_interleave)

    def forward(self, query, key, value, mask=None, rope=None):
        Q = ...   # TODO: project, split into self.num_heads
        K = ...   # TODO: project, split into self.num_kv_heads
        V = ...
        ...       # TODO: RoPE (same as MHA: it works per head)
        ...       # TODO: repeat K and V up to num_heads
        ...       # TODO: self.attention, _combine_heads, out_proj
        return output, attention_weights

# src/components/transformer.py line 221:
            self.self_attention = ...  # TODO
# YAML:  attention_type: "gqa"   num_kv_heads: 2
