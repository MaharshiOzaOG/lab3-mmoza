class DeepSeekMoE(nn.Module):
    """DeepSeek-V3 style: always-on shared expert(s) + many small routed experts,
    sigmoid affinities, and a per-expert BIAS (not an aux loss) for load balance."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int = 16, top_k: int = 3,
                 num_shared: int = 1, dropout: float = 0.1, activation: str = "silu",
                 bias_update_speed: float = 1e-3):
        super().__init__()
        d_expert = d_ff // (top_k + num_shared)     # fine-grained: active compute ~= one dense FFN
        self.num_experts, self.top_k, self.gamma = num_experts, top_k, bias_update_speed
        self.shared = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_expert, dropout, activation) for _ in range(num_shared)])
        self.experts = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_expert, dropout, activation) for _ in range(num_experts)])
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts))   # not trained by the optimizer
        self.aux_loss = torch.zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        s = torch.sigmoid(self.gate(flat))                             # (N, E) affinities in (0, 1)
        _, idx = torch.topk(s + self.expert_bias, self.top_k, dim=-1)  # bias decides WHO is picked ...
        w = s.gather(-1, idx)
        w = w / w.sum(dim=-1, keepdim=True)                            # ... but not HOW MUCH they count

        out = sum(expert(flat) for expert in self.shared)              # every token, every time
        for k in range(self.top_k):
            for e, expert in enumerate(self.experts):
                rows = (idx[:, k] == e).nonzero(as_tuple=True)[0]
                if rows.numel():
                    out = out.index_add(0, rows, expert(flat[rows]) * w[rows, k:k + 1])

        if self.training:                                              # balance without a loss term
            with torch.no_grad():
                load = torch.bincount(idx.flatten(), minlength=self.num_experts).float()
                self.expert_bias += self.gamma * torch.sign(load.mean() - load)   # busy -> down, idle -> up
        return out.view(B, T, D)
