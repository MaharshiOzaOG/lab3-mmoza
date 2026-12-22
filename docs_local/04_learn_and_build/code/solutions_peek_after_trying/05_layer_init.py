        elif attention_type == "gqa":
            if num_kv_heads is None:
                num_kv_heads = num_heads // 2
            self.self_attention = GroupedQueryAttention(d_model, num_heads, num_kv_heads, dropout)
