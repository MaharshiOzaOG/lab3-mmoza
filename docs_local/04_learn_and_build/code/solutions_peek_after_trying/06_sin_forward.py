    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        # with a KV cache the new token is at position start_pos, not 0
        x = x + self.pe[:, start_pos:start_pos + x.size(1)]
        return self.dropout(x)
