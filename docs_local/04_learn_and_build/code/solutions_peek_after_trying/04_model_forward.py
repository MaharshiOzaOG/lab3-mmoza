    def forward(self, input_ids, attention_mask=None, return_hidden_states=False):
        batch_size, seq_len = input_ids.shape
        x = self.token_embedding(input_ids)

        if self.config.pos_encoding_type in ["sinusoidal", "learned"]:
            x = self.pos_encoding(x)                   # additive: position goes into x
        rope = self.pos_encoding if self.config.pos_encoding_type == "rope" else None

        causal_mask = create_causal_mask(seq_len, input_ids.device)
        if attention_mask is not None:
            mask = causal_mask * create_padding_mask(input_ids, self.config.pad_token_id)
        else:
            mask = causal_mask

        hidden_states = [] if return_hidden_states else None
        for layer in self.layers:
            if return_hidden_states:
                hidden_states.append(x)
            x = layer(x, self_attn_mask=mask, rope=rope)   # rotary: position goes into q.k

        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits, hidden_states
