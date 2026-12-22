    def forward(self, input_ids, attention_mask=None, return_hidden_states=False,
                past_kvs=None, use_cache=False):
        batch_size, seq_len = input_ids.shape
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)   # tokens already cached

        x = self.token_embedding(input_ids)
        if self.config.pos_encoding_type == "sinusoidal":
            x = self.pos_encoding(x, start_pos=past_len)   # THE classic bug: not position 0
        elif self.config.pos_encoding_type == "learned":
            x = self.pos_encoding(x)
        rope = self.pos_encoding if self.config.pos_encoding_type == "rope" else None

        mask = create_causal_mask(seq_len, input_ids.device, past_len=past_len)
        if attention_mask is not None:
            assert past_len == 0, "padding + KV cache not supported in this simple version"
            mask = mask * create_padding_mask(input_ids, self.config.pad_token_id)

        hidden_states = [] if return_hidden_states else None
        presents = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            if return_hidden_states:
                hidden_states.append(x)
            out = layer(x, self_attn_mask=mask, rope=rope, start_pos=past_len,
                        past_kv=None if past_kvs is None else past_kvs[i], use_cache=use_cache)
            if use_cache:
                x, present = out
                presents.append(present)
            else:
                x = out

        logits = self.lm_head(self.final_norm(x))
        if use_cache:
            return logits, hidden_states, presents
        return logits, hidden_states
