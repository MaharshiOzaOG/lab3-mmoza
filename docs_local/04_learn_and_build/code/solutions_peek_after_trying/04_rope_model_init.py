        elif config.pos_encoding_type == "rope":
            # One table shared by every layer; it rotates q/k inside attention (per head)
            self.pos_encoding = RotaryPositionalEmbedding(dim=config.head_dim, max_len=config.max_seq_len)
