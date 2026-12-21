# ---- src/components/positional.py : RotaryPositionalEmbedding --------------------------
        inv_freq = ...        # TODO (line 131): theta_i = base^(-2i/dim), shape (dim/2,)

    def _set_cos_sin_cache(self, seq_len):
        self.max_seq_len_cached = seq_len
        t = ...               # TODO: positions 0..seq_len-1 (same device/dtype as inv_freq)
        freqs = ...           # TODO: (seq_len, dim/2) angle table  pos * theta_i
        emb = ...             # TODO: (seq_len, dim)  - which pairing does rotate_half imply?
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x):
        x1, x2 = ...          # TODO
        return ...            # TODO: (a, b) -> (-b, a)

    def forward(self, q, k, start_pos: int = 0):   # start_pos: you'll need it for the KV cache
        ...                   # TODO: slice cos/sin for positions start_pos .. start_pos+T-1,
        ...                   #       view as (1, 1, T, dim), apply  x*cos + rotate_half(x)*sin
        return q_embed, k_embed

# ---- src/model/language_model.py, line 66 ----------------------------------------------
            self.pos_encoding = ...  # TODO: ONE RoPE module, dim = head_dim (not d_model!)

# ---- the plumbing: model.forward -> layer.forward -> attention.forward ----------------
# model.forward (lines 190-205):  rope = self.pos_encoding if rope else None;  layer(x, self_attn_mask=mask, rope=rope)
# TransformerDecoderLayer.forward (line 252): add  rope=None,  pass  rope=rope  to self.self_attention(...)
# MultiHeadAttention.forward (line 181): add  rope=None, and after _split_heads:
        if rope is not None:
            Q, K = ...        # TODO: why Q and K but never V?
