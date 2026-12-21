# 1) attention.py: create_causal_mask(seq_len, device, past_len=0) -> (1, 1, seq_len, past_len+seq_len)
    mask = ...   # TODO: torch.tril(..., diagonal=?)   new token i may see cache + new tokens <= i

# 2) attention.py: MultiHeadAttention.forward(..., start_pos=0, past_kv=None, use_cache=False)
        if rope is not None:
            Q, K = rope(Q, K, start_pos)
        if past_kv is not None:
            K = ...   # TODO: glue cached keys in front (which dim is time?)
            V = ...
        ...           # TODO: attention as before
        if use_cache:
            return output, attention_weights, ...   # TODO: what must the next step receive?
        return output, attention_weights
#    (GroupedQueryAttention: same, but cache K, V BEFORE _repeat_kv. Why?)

# 3) transformer.py: TransformerDecoderLayer.forward(..., rope, start_pos, past_kv, use_cache)
#    pass them through; if use_cache: return x, present

# 4) positional.py: SinusoidalPositionalEncoding.forward(x, start_pos=0)
        x = x + self.pe[:, ...]   # TODO: the classic bug lives here

# 5) language_model.py: forward(..., past_kvs=None, use_cache=False)
        past_len = ...            # TODO: read it off past_kvs[0][0]
        ...                       # TODO: pos-encoding at start_pos=past_len, mask with past_len,
        ...                       #       give layer i past_kvs[i], collect presents
        if use_cache:
            return logits, hidden_states, presents

# 6) language_model.py: generate(..., use_cache=True)
            for _ in range(max_new_tokens):
                if past is None:
                    inp = ...     # TODO: step 1 feeds what?
                else:
                    inp = ...     # TODO: later steps feed what?
                logits, _, past = self(inp, past_kvs=past, use_cache=True)
                ...               # TODO: what happens when the cache reaches max_seq_len (512)?
