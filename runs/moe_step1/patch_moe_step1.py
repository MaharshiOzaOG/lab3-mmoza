"""MoE step 1 code patch (2026-12-22). Applied once; keeps CRLF. Copies of the old files: *.before_moe_step1"""
def rep(p, old, new):
    t = open(p, newline="").read()
    old = old.replace("\r\n", "\n").replace("\n", "\r\n"); new = new.replace("\r\n", "\n").replace("\n", "\r\n")
    assert t.count(old) == 1, (p, old[:70], t.count(old))
    open(p, "w", newline="").write(t.replace(old, new))

FF = "src/components/feedforward.py"

# ---------- helper: one expert of either kind ----------
rep(FF, '''class MixtureOfExperts(nn.Module):''', '''def make_expert(d_model: int, hidden: int, dropout: float, activation: str, expert_type: str) -> nn.Module:
    """MOE STEP 1: one expert. "plain" = linear -> activation -> linear (2 matrices).
    "swiglu" = the same gated FFN as the dense model (3 matrices), so MoE vs dense only differs in the routing."""
    if expert_type == "plain":
        return PositionWiseFeedForward(d_model, hidden, dropout, activation)
    elif expert_type == "swiglu":
        return GLUFeedForward(d_model, hidden, dropout, activation="silu")
    else:
        raise ValueError(f"Unknown expert_type: {expert_type}")


def run_experts(flat, experts, expert_indices, weights, output):
    """MOE STEP 1: add each chosen expert's output into `output`.
    One pass per expert: the expert runs once on every token that picked it (in any of its top-k slots).

    flat:           (N, d_model)  the tokens
    expert_indices: (N, top_k)    which experts each token picked
    weights:        (N, top_k)    how much each pick counts
    output:         (N, d_model)  the sum so far
    """
    for e, expert in enumerate(experts):
        rows, slot = (expert_indices == e).nonzero(as_tuple=True)   # token number, and which of its k picks it was
        if rows.numel() == 0:
            continue                                                 # nobody picked expert e
        expert_out = expert(flat[rows]) * weights[rows, slot].unsqueeze(-1)   # (n_rows, d_model)
        output = output.index_add(0, rows, expert_out.to(output.dtype))     # put each row back at its token
    return output


class MixtureOfExperts(nn.Module):''')

# ---------- MixtureOfExperts ----------
rep(FF, '''        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
''', '''        dropout: float = 0.1,
        activation: str = "relu",
        expert_type: str = "plain",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
        self.record_routing = False  # MOE STEP 1: when True, keep the last routing in self.last_routing (for the logs)
        self.last_routing = None
''')
rep(FF, '''        self.experts = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_ff, dropout, activation) for _ in range(num_experts)]
        )  # FEATURE: num_experts separate FFNs''', '''        self.experts = nn.ModuleList(
            [make_expert(d_model, d_ff, dropout, activation, expert_type) for _ in range(num_experts)]
        )  # FEATURE: num_experts separate FFNs  # MOE STEP 1: plain or swiglu''')
rep(FF, '''        for k in range(self.top_k):
            for e in range(self.num_experts):
                # FEATURE: rows = the tokens whose k-th choice is expert e
                rows = (expert_indices[:, k] == e).nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    continue
                expert_out = self.experts[e](flat[rows])         # (n_rows, d_model)
                expert_out = expert_out * gate_probs[rows, k:k + 1]  # weight by the router probability
                output = output.index_add(0, rows, expert_out.to(output.dtype))  # put the rows back in place (keeps gradients); .to() for mixed precision

        self.aux_loss = self.load_balancing_loss(gate_logits, expert_indices)  # FEATURE''', '''        # MOE STEP 1: was a loop over (k, expert); now one pass per expert, same result, fewer small steps
        output = run_experts(flat, self.experts, expert_indices, gate_probs, output)

        self.aux_loss = self.load_balancing_loss(gate_logits, expert_indices)  # FEATURE
        if self.record_routing:  # MOE STEP 1: saved for the routing logs only, never used for training
            self.last_routing = {
                "indices": expert_indices.detach(),                       # (N, top_k)
                "weights": gate_probs.detach(),                           # (N, top_k)
                "probs": F.softmax(gate_logits.detach().float(), dim=-1), # (N, num_experts)
            }''')

# ---------- DeepSeekMoE ----------
rep(FF, '''        activation: str = "silu",
        bias_update_speed: float = 1e-3,
    ):
        super().__init__()
        d_expert = d_ff // (top_k + num_shared)  # small experts: active compute is about one normal FFN
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed

        self.shared = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_expert, dropout, activation) for _ in range(num_shared)]
        )
        self.experts = nn.ModuleList(
            [PositionWiseFeedForward(d_model, d_expert, dropout, activation) for _ in range(num_experts)]
        )''', '''        activation: str = "silu",
        bias_update_speed: float = 1e-3,
        expert_type: str = "plain",
    ):
        super().__init__()
        d_expert = d_ff // (top_k + num_shared)  # small experts: active compute is about one normal FFN
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed
        self.record_routing = False  # MOE STEP 1: when True, keep the last routing in self.last_routing (for the logs)
        self.last_routing = None

        self.shared = nn.ModuleList(
            [make_expert(d_model, d_expert, dropout, activation, expert_type) for _ in range(num_shared)]
        )
        self.experts = nn.ModuleList(
            [make_expert(d_model, d_expert, dropout, activation, expert_type) for _ in range(num_experts)]
        )  # MOE STEP 1: plain or swiglu''')
rep(FF, '''        for k in range(self.top_k):
            for e in range(self.num_experts):
                rows = (expert_indices[:, k] == e).nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    continue
                expert_out = self.experts[e](flat[rows]) * weights[rows, k:k + 1]
                output = output.index_add(0, rows, expert_out.to(output.dtype))
''', '''        output = run_experts(flat, self.experts, expert_indices, weights, output)  # MOE STEP 1: one pass per expert

        if self.record_routing:  # MOE STEP 1: saved for the routing logs only
            self.last_routing = {
                "indices": expert_indices.detach(),   # (N, top_k)
                "weights": weights.detach(),          # (N, top_k)
                "probs": scores.detach().float(),     # (N, num_experts) sigmoid scores, each in (0, 1)
            }
''')

# ---------- create_ffn: pass expert_type / num_shared ----------
rep(FF, '''            top_k=kwargs.get("top_k", 2),
            dropout=dropout,
            activation=activation,
        )  # FEATURE''', '''            top_k=kwargs.get("top_k", 2),
            dropout=dropout,
            activation=activation,
            expert_type=kwargs.get("expert_type", "plain"),  # MOE STEP 1
        )  # FEATURE''')
rep(FF, '''            num_shared=kwargs.get("num_shared", 1),
            dropout=dropout,
            activation=activation,
        )  # FEATURE''', '''            num_shared=kwargs.get("num_shared", 1),
            dropout=dropout,
            activation=activation,
            expert_type=kwargs.get("expert_type", "plain"),  # MOE STEP 1
        )  # FEATURE''')

# ---------- transformer layer ----------
TR = "src/components/transformer.py"
rep(TR, '''        num_experts: int = 8,
        top_k_experts: int = 2,
    ):''', '''        num_experts: int = 8,
        top_k_experts: int = 2,
        num_shared_experts: int = 1,
        expert_type: str = "plain",
    ):''')
rep(TR, '''num_experts=num_experts, top_k=top_k_experts)''', '''num_experts=num_experts, top_k=top_k_experts,
                              num_shared=num_shared_experts, expert_type=expert_type)''')

# ---------- language model ----------
LM = "src/model/language_model.py"
rep(LM, '''                                            top_k_experts=config.top_k_experts,
''', '''                                            top_k_experts=config.top_k_experts,
                                            num_shared_experts=config.num_shared_experts,  # MOE STEP 1
                                            expert_type=config.expert_type,
''')

# ---------- config ----------
CF = "src/model/config.py"
rep(CF, '''    num_experts: int = 8
    top_k_experts: int = 2
''', '''    num_experts: int = 8
    top_k_experts: int = 2
    num_shared_experts: int = 1  # MOE STEP 1: always-on experts ("moe_ds" only)
    expert_type: str = "plain"   # MOE STEP 1: "plain" (2 matrices) or "swiglu" (same as the dense SwiGLU FFN)
''')
rep(CF, '''            "top_k_experts": self.top_k_experts,
''', '''            "top_k_experts": self.top_k_experts,
            "num_shared_experts": self.num_shared_experts,
            "expert_type": self.expert_type,
''')

# ---------- train script ----------
TM = "scripts/train_model.py"
rep(TM, '''        top_k_experts=config["model"].get("top_k_experts", 2),
''', '''        top_k_experts=config["model"].get("top_k_experts", 2),
        num_shared_experts=config["model"].get("num_shared_experts", 1),  # MOE STEP 1
        expert_type=config["model"].get("expert_type", "plain"),
''')
print("patched")
