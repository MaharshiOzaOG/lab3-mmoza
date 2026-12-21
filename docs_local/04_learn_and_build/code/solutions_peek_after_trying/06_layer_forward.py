    def forward(self, x, encoder_output=None, self_attn_mask=None, cross_attn_mask=None,
                rope=None, start_pos=0, past_kv=None, use_cache=False):
        if self_attn_mask is None:
            self_attn_mask = create_causal_mask(x.size(1), x.device)
        cache_args = dict(rope=rope, start_pos=start_pos, past_kv=past_kv, use_cache=use_cache)

        if self.norm_position == "pre":
            normed = self.norm1(x)
            attn = self.self_attention(normed, normed, normed, self_attn_mask, **cache_args)
            x = x + self.dropout(attn[0])
            x = x + self.dropout(self.ffn(self.norm3(x)))
        else:  # post-norm
            attn = self.self_attention(x, x, x, self_attn_mask, **cache_args)
            x = self.norm1(x + self.dropout(attn[0]))
            x = self.norm3(x + self.dropout(self.ffn(x)))

        if use_cache:
            return x, attn[2]          # attn = (output, weights, present)
        return x
