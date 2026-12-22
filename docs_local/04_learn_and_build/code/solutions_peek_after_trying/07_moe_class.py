class MixtureOfExperts(nn.Module):
    """Top-k MoE: a router scores E experts per token; only the best k run."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2,
                 dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
        self.gate = nn.Linear(d_model, num_experts, bias=False)                  # the router
        self.experts = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_ff, dropout, activation) for _ in range(num_experts)])
        self.dropout = nn.Dropout(dropout)
        self.aux_loss = torch.zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)                                   # (N, D), N = B*T tokens
        gate_logits = self.gate(flat)                             # (N, E)
        gate_scores, expert_indices = torch.topk(gate_logits, self.top_k, dim=-1)   # (N, k)
        gate_probs = F.softmax(gate_scores, dim=-1)               # renormalise over the k chosen

        output = torch.zeros_like(flat)
        for k in range(self.top_k):
            for e, expert in enumerate(self.experts):
                rows = (expert_indices[:, k] == e).nonzero(as_tuple=True)[0]   # tokens whose k-th pick is e
                if rows.numel() == 0:
                    continue
                y = expert(flat[rows]) * gate_probs[rows, k:k + 1]
                output = output.index_add(0, rows, y)              # scatter back (autograd-safe)

        self.aux_loss = self.load_balancing_loss(gate_logits, expert_indices)
        return output.view(B, T, D)

    def load_balancing_loss(self, gate_logits: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        """Switch-Transformer loss  E * sum_i f_i * P_i.  = 1.0 when perfectly balanced."""
        probs = F.softmax(gate_logits, dim=-1)                    # (N, E)
        P = probs.mean(dim=0)                                     # mean router prob per expert (has grad)
        counts = torch.bincount(expert_indices.flatten(), minlength=self.num_experts).float()
        f = counts / counts.sum()                                 # fraction of picks per expert (no grad)
        return self.num_experts * torch.sum(f * P)
