        self.ffn = create_ffn(ffn_type=ffn_type, d_model=d_model, d_ff=d_ff, dropout=dropout,
                              activation=activation, num_experts=num_experts, top_k=top_k_experts)
