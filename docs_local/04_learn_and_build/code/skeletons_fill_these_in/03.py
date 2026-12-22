class GLUFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, activation="silu"):
        super().__init__()
        self.linear1 = ...    # TODO: ONE Linear that makes value AND gate: d_model -> ?
        self.linear2 = ...    # TODO: d_ff -> d_model
        self.activation = ... # TODO: get_activation(...), but "sigmoid" isn't in that dict
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                    # x: (B, T, d_model)
        x = ...                              # TODO: (B, T, 2*d_ff)
        x1, x2 = ...                         # TODO: split into value and gate
        x = ...                              # TODO: gate it
        return ...                           # TODO: dropout, then linear2

# create_ffn (lines 331-338): return GLUFeedForward with "sigmoid" / "silu" / "gelu"
# YAML:  ffn_type: "swiglu"   d_ff: 1024   (why 1024 and not 1536? see the math box)
