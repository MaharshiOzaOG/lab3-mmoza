class MixtureOfExperts(nn.Module):
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2, dropout=0.1, activation="relu"):
        ...
        self.gate = ...      # TODO: the router, d_model -> num_experts
        self.experts = ...   # TODO: ModuleList of PositionWiseFeedForward

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)                      # route tokens, not sequences
        gate_logits = ...                            # TODO (N, E)
        gate_scores, expert_indices = ...            # TODO: top-k
        gate_probs = ...                             # TODO: softmax over the k you kept
        output = torch.zeros_like(flat)
        for k in range(self.top_k):
            for e, expert in enumerate(self.experts):
                rows = ...                           # TODO: which tokens picked e as k-th choice?
                ...                                  # TODO: run expert on those rows only, weight,
                                                     #       scatter back with index_add
        self.aux_loss = self.load_balancing_loss(gate_logits, expert_indices)
        return output.view(B, T, D)

    def load_balancing_loss(self, gate_logits, expert_indices):
        P = ...   # TODO: mean router probability per expert  (carries gradient)
        f = ...   # TODO: fraction of top-k picks per expert  (bincount, no gradient)
        return ...  # TODO: E * sum(f * P)

# wiring: create_ffn "moe" branch (line 339-340); TransformerDecoderLayer.__init__ gets
# num_experts / top_k_experts and passes them to create_ffn (line 233); the model passes
# config.num_experts / config.top_k_experts (lines 76-88) - those config fields ALREADY exist.
# trainer.py lines 132-133:
            raw_loss = loss.detach()
            aux = ...   # TODO: sum of layer.ffn.aux_loss over self.model.layers (0 if absent)
            loss = loss + 0.01 * aux
            loss = loss / self.gradient_accumulation_steps

# ---- step 2: class DeepSeekMoE (new, under MixtureOfExperts) -----------------------
#   shared experts: run on every token        routed: 16 small experts (d_ff // 4), top-3
#   s = sigmoid(gate(x));  pick top-k of (s + expert_bias);  weights = s[picked] / sum
#   in training, no_grad:  expert_bias += gamma * sign(mean_load - load)
#   register_buffer("expert_bias", ...)  -> saved in the checkpoint, never touched by AdamW
