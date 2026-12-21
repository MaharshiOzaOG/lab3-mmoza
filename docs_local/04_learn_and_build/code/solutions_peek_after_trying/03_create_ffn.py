    if ffn_type == "standard":
        return PositionWiseFeedForward(d_model, d_ff, dropout, activation)
    elif ffn_type == "glu":
        return GLUFeedForward(d_model, d_ff, dropout, activation="sigmoid")
    elif ffn_type == "swiglu":
        return GLUFeedForward(d_model, d_ff, dropout, activation="silu")
    elif ffn_type == "geglu":
        return GLUFeedForward(d_model, d_ff, dropout, activation="gelu")
    elif ffn_type == "moe":
        return MixtureOfExperts(d_model, d_ff, num_experts=kwargs.get("num_experts", 8),
                                top_k=kwargs.get("top_k", 2), dropout=dropout, activation=activation)
    elif ffn_type == "moe_ds":
        return DeepSeekMoE(d_model, d_ff, num_experts=kwargs.get("num_experts", 16),
                           top_k=kwargs.get("top_k", 3), num_shared=kwargs.get("num_shared", 1),
                           dropout=dropout, activation=activation)
    else:
        raise ValueError(f"Unknown FFN type: {ffn_type}")
