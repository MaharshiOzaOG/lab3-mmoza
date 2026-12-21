class GLUFeedForward(nn.Module):
    """Gated FFN: out = W2( a * act(g) ),  [a | g] = W1 x.  act=silu -> SwiGLU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = "silu"):
        super().__init__()
        self.linear1 = nn.Linear(d_model, 2 * d_ff)   # value half + gate half in one matmul
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.Sigmoid() if activation == "sigmoid" else get_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)                      # (B, T, 2*d_ff)
        x1, x2 = torch.chunk(x, 2, dim=-1)       # value, gate: (B, T, d_ff) each
        x = x1 * self.activation(x2)             # the gate decides how much of each feature passes
        x = self.dropout(x)
        return self.linear2(x)                   # (B, T, d_model)
