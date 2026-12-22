    def forward(self, x, encoder_output=None, self_attn_mask=None, cross_attn_mask=None, rope=None):
        # (cross-attention stubs removed: this decoder-only model never uses them)
        if self_attn_mask is None:
            self_attn_mask = create_causal_mask(x.size(1), x.device)

        if self.norm_position == "pre":
            normed = self.norm1(x)
            attn_output, _ = self.self_attention(normed, normed, normed, self_attn_mask, rope=rope)
            x = x + self.dropout(attn_output)
            x = x + self.dropout(self.ffn(self.norm3(x)))
        else:  # post-norm
            attn_output, _ = self.self_attention(x, x, x, self_attn_mask, rope=rope)
            x = self.norm1(x + self.dropout(attn_output))
            x = self.norm3(x + self.dropout(self.ffn(x)))
        return x
