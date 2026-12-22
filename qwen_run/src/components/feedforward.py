"""
Feed-Forward Networks for Transformer Models

Required baseline scope in this file:
1. Standard Position-wise Feed-Forward Network (FFN)
2. One working FFN path for the baseline, usually the standard FFN

Optional extension in this file:
3. Gated Linear Unit (GLU) variants such as SwiGLU / GeGLU
4. Simple Mixture of Experts (MoE)

Feed-forward networks are applied position-wise (independently to each position)
and provide the model with non-linear transformations.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import get_activation


class PositionWiseFeedForward(nn.Module):
    """
    Standard Position-wise Feed-Forward Network.

    This is the FFN used in the original Transformer paper. It consists of two
    linear transformations with an activation function in between.

    Formula:
        FFN(x) = activation(xW1 + b1)W2 + b2

    Structure:
        Linear(d_model -> d_ff) -> Activation -> Dropout -> Linear(d_ff -> d_model)

    Args:
        d_model: Dimension of the model (input and output dimension)
        d_ff: Dimension of the feed-forward layer (hidden dimension)
        dropout: Dropout probability
        activation: Activation function name ("relu", "gelu", "silu")
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()

        # TODO: Create first linear layer (d_model -> d_ff)
        # Hint: Use nn.Linear(d_model, d_ff)
        self.linear1 = nn.Linear(d_model, d_ff)  # STUDENT TODO

        # TODO: Create second linear layer (d_ff -> d_model)
        self.linear2 = nn.Linear(d_ff, d_model)  # STUDENT TODO

        # TODO: Get activation function
        # Hint: Use get_activation(activation)
        self.activation = get_activation(activation)  # STUDENT TODO

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply position-wise feed-forward network.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # TODO: Apply FFN: linear1 -> activation -> dropout -> linear2
        # Hint: Chain the operations: self.linear1(x), self.activation(...), etc.
        x = self.linear1(x)  # STUDENT TODO (apply linear1)
        x = self.activation(x)  # STUDENT TODO (apply activation)
        x = self.dropout(x)  # STUDENT TODO (apply dropout)
        x = self.linear2(x)  # STUDENT TODO (apply linear2)

        return x


class GLUFeedForward(nn.Module):
    """
    Gated Linear Unit (GLU) Feed-Forward Network.

    GLU variants use a gating mechanism to control information flow. They have been
    shown to improve performance in language models.

    There are several variants:
    - GLU: gate with sigmoid activation
    - SwiGLU: gate with SiLU/Swish activation (used in LLaMA)
    - GeGLU: gate with GELU activation (used in some transformers)

    Formula:
        GLU(x) = (xW1 + b1) ⊗ activation(xW2 + b2)
    where ⊗ is element-wise multiplication.

    In practice, we can compute both projections together and split:
        GLU(x) = Linear(x)[:, :d_ff] ⊗ activation(Linear(x)[:, d_ff:])

    Structure:
        Linear(d_model -> 2*d_ff) -> Split -> [Identity, Activation] -> Multiply -> Linear(d_ff -> d_model)

    Args:
        d_model: Dimension of the model
        d_ff: Dimension of the feed-forward layer
        dropout: Dropout probability
        activation: Activation function for gating ("sigmoid", "silu", "gelu")
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()

        # TODO: Create first linear layer (d_model -> 2*d_ff)
        # Note: We project to 2*d_ff because we'll split into two parts
        # Hint: Use nn.Linear(d_model, 2 * d_ff)
        self.linear1 = nn.Linear(d_model, 2 * d_ff)  # FEATURE: value half + gate half in one matmul

        # TODO: Create second linear layer (d_ff -> d_model)
        self.linear2 = nn.Linear(d_ff, d_model)

        # TODO: Get activation function for gating
        if activation == "sigmoid":  # FEATURE: plain GLU uses sigmoid (not in get_activation)
            self.activation = nn.Sigmoid()
        else:
            self.activation = get_activation(activation)  # "silu" -> SwiGLU, "gelu" -> GeGLU

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply GLU feed-forward network.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # TODO: Apply first linear layer
        x = self.linear1(x)  # FEATURE: (B, T, 2*d_ff)

        # TODO: Split into two parts along the last dimension
        # Hint: Use torch.chunk(x, 2, dim=-1)
        x1, x2 = torch.chunk(x, 2, dim=-1)  # value, gate: (B, T, d_ff) each

        # TODO: Apply gating: x1 * activation(x2)
        # Hint: Element-wise multiplication
        x = x1 * self.activation(x2)  # the gate decides how much of each feature passes

        # TODO: Apply dropout and second linear layer
        x = self.dropout(x)
        x = self.linear2(x)  # (B, T, d_model)

        return x


def make_expert(d_model: int, hidden: int, dropout: float, activation: str, expert_type: str) -> nn.Module:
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


class MixtureOfExperts(nn.Module):
    """
    OPTIONAL EXTENSION.

    Simple Mixture of Experts (MoE) Feed-Forward Network.

    MoE uses multiple "expert" networks and a gating mechanism to route inputs
    to different experts. This allows the model to specialize different experts
    for different types of inputs.

    Structure:
    1. Gating network: Computes routing probabilities for each expert
    2. Expert networks: Multiple FFN networks
    3. Routing: Select top-k experts for each token
    4. Combination: Weighted sum of expert outputs

    This is a simplified version. Production MoE systems (like in Switch Transformer)
    have additional features like load balancing losses and more sophisticated routing.

    Args:
        d_model: Dimension of the model
        d_ff: Dimension of each expert's feed-forward layer
        num_experts: Number of expert networks
        top_k: Number of experts to route each token to
        dropout: Dropout probability
        activation: Activation function for experts
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        expert_type: str = "plain",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
        self.record_routing = False  # MOE STEP 1: when True, keep the last routing in self.last_routing (for the logs)
        self.last_routing = None

        # TODO: Create gating network (router)
        # This is a simple linear layer that outputs logits for each expert
        # Hint: Use nn.Linear(d_model, num_experts)
        self.gate = nn.Linear(d_model, num_experts, bias=False)  # FEATURE: the router, one score per expert

        # TODO: Create expert networks
        # Each expert is a standard FFN
        # Hint: Use nn.ModuleList with PositionWiseFeedForward for each expert
        self.experts = nn.ModuleList(
            [make_expert(d_model, d_ff, dropout, activation, expert_type) for _ in range(num_experts)]
        )  # FEATURE: num_experts separate FFNs  # MOE STEP 1: plain or swiglu

        self.dropout = nn.Dropout(dropout)

        # FEATURE: the load-balance loss of the last forward pass. The trainer reads it
        # and adds  moe_aux_coef * aux_loss  to the main loss.
        self.aux_loss = torch.zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply mixture of experts.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape

        # TODO: Compute gating scores
        # Shape: (batch_size, seq_len, num_experts)
        # Hint: Apply self.gate(x)
        flat = x.reshape(-1, d_model)  # FEATURE: (N, d_model), N = batch_size * seq_len tokens
        gate_logits = self.gate(flat)  # (N, num_experts)

        # TODO: Get top-k experts for each token
        # Hint: Use torch.topk(gate_logits, self.top_k, dim=-1)
        # This returns (values, indices) where:
        #   values: top-k gate logits
        #   indices: indices of top-k experts
        gate_scores, expert_indices = torch.topk(gate_logits, self.top_k, dim=-1)  # (N, top_k) each

        # TODO: Apply softmax to gate scores to get routing probabilities
        # Hint: Use F.softmax(gate_scores, dim=-1)
        gate_probs = F.softmax(gate_scores, dim=-1)  # (N, top_k), the k chosen weights add up to 1

        # Initialize output
        output = torch.zeros_like(flat)  # FEATURE: (N, d_model)

        # TODO: Route to experts and combine outputs
        # For each of the top-k experts:
        #   1. Get the expert index
        #   2. Apply the expert to the input
        #   3. Weight by the gate probability
        #   4. Add to output
        #
        # Hint: Loop over self.top_k
        # For each k:
        #   expert_idx = expert_indices[:, :, k]  # Shape: (batch, seq_len)
        #   expert_prob = gate_probs[:, :, k:k+1]  # Shape: (batch, seq_len, 1)
        #   Then apply the expert and weight by probability
        #
        # Note: This is a simplified implementation. In practice, you'd want to
        # batch the expert computations for efficiency.

        # MOE STEP 1: was a loop over (k, expert); now one pass per expert, same result, fewer small steps
        output = run_experts(flat, self.experts, expert_indices, gate_probs, output)

        self.aux_loss = self.load_balancing_loss(gate_logits, expert_indices)  # FEATURE
        if self.record_routing:  # MOE STEP 1: saved for the routing logs only, never used for training
            self.last_routing = {
                "indices": expert_indices.detach(),                       # (N, top_k)
                "weights": gate_probs.detach(),                           # (N, top_k)
                "probs": F.softmax(gate_logits.detach().float(), dim=-1), # (N, num_experts)
            }
        return output.view(batch_size, seq_len, d_model)

    def load_balancing_loss(self, gate_logits: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage uniform expert usage.

        This auxiliary loss encourages the model to use all experts equally,
        preventing the model from only using a few experts.

        FEATURE: uses the Switch Transformer loss
            loss = num_experts * sum_i ( f_i * P_i )
            f_i = fraction of picks that went to expert i   (counted, no gradient)
            P_i = average router probability for expert i   (has gradient)
        It is 1.0 when all experts get the same share, and bigger when a few
        experts take most tokens.

        Args:
            gate_logits: Gate logits of shape (num_tokens, num_experts)
            expert_indices: Chosen experts of shape (num_tokens, top_k)

        Returns:
            Scalar load balancing loss
        """
        # TODO: Compute the fraction of tokens routed to each expert
        # Hint: Use softmax on gate_logits, then average over batch and sequence
        # Shape: (num_experts,)
        probs = F.softmax(gate_logits, dim=-1)  # (N, num_experts)
        P = probs.mean(dim=0)                   # (num_experts,)
        counts = torch.bincount(expert_indices.flatten(), minlength=self.num_experts).float()
        expert_usage = counts / counts.sum()    # f_i, (num_experts,)

        # TODO: Compute coefficient of variation (CV) as load balancing loss
        # CV = std / mean
        # We want to minimize this to encourage uniform distribution
        # Hint: Use torch.std() and torch.mean()
        loss = self.num_experts * torch.sum(expert_usage * P)  # FEATURE: Switch loss instead of CV

        return loss


class DeepSeekMoE(nn.Module):
    """
    OPTIONAL EXTENSION (extra, from the study pack).

    DeepSeek style MoE:
    - shared expert(s): run on every token
    - many small routed experts: each token picks top_k of them
    - sigmoid router scores
    - load balance with a per-expert BIAS instead of a loss:
      busy experts get their bias lowered, idle ones raised (no gradients)

    Args:
        d_model: Dimension of the model
        d_ff: Total FFN budget; each expert gets d_ff // (top_k + num_shared)
        num_experts: Number of routed experts
        top_k: Routed experts per token
        num_shared: Always-on shared experts
        dropout: Dropout probability
        activation: Activation function for experts
        bias_update_speed: How much a bias moves each training step
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 16,
        top_k: int = 3,
        num_shared: int = 1,
        dropout: float = 0.1,
        activation: str = "silu",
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
        )  # MOE STEP 1: plain or swiglu
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts))  # saved with the model, not trained
        self.aux_loss = torch.zeros(())  # no aux loss here; kept so the trainer code works the same

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        flat = x.reshape(-1, d_model)                    # (N, d_model)

        scores = torch.sigmoid(self.gate(flat))          # (N, num_experts), each in (0, 1)
        _, expert_indices = torch.topk(scores + self.expert_bias, self.top_k, dim=-1)  # bias decides WHO is picked
        weights = scores.gather(-1, expert_indices)      # (N, top_k) ... but not HOW MUCH they count
        weights = weights / weights.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(flat)
        for expert in self.shared:                       # every token, every time
            output = output + expert(flat)
        output = run_experts(flat, self.experts, expert_indices, weights, output)  # MOE STEP 1: one pass per expert

        if self.record_routing:  # MOE STEP 1: saved for the routing logs only
            self.last_routing = {
                "indices": expert_indices.detach(),   # (N, top_k)
                "weights": weights.detach(),          # (N, top_k)
                "probs": scores.detach().float(),     # (N, num_experts) sigmoid scores, each in (0, 1)
            }

        if self.training:                                # balance without a loss term
            with torch.no_grad():
                load = torch.bincount(expert_indices.flatten(), minlength=self.num_experts).float()
                self.expert_bias += self.bias_update_speed * torch.sign(load.mean() - load)  # busy -> down, idle -> up
        return output.view(batch_size, seq_len, d_model)


# Factory function to create FFN based on type
def create_ffn(
    ffn_type: str,
    d_model: int,
    d_ff: int,
    dropout: float = 0.1,
    activation: str = "relu",
    **kwargs,
) -> nn.Module:
    """
    Factory function to create feed-forward network of specified type.

    Args:
        ffn_type: Type of FFN ("standard", "glu", "swiglu", "geglu", "moe")
        d_model: Model dimension
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        activation: Activation function
        **kwargs: Additional arguments for specific FFN types (e.g., num_experts for MoE)

    Returns:
        Feed-forward network module
    """
    # TODO: Create and return the appropriate FFN based on ffn_type
    # Hint: Use if-elif-else or a dictionary
    if ffn_type == "standard":
        return PositionWiseFeedForward(d_model, d_ff, dropout, activation)  # STUDENT TODO
    elif ffn_type == "glu":
        return GLUFeedForward(d_model, d_ff, dropout, activation="sigmoid")  # FEATURE
    elif ffn_type == "swiglu":
        # SwiGLU uses SiLU activation
        return GLUFeedForward(d_model, d_ff, dropout, activation="silu")  # FEATURE
    elif ffn_type == "geglu":
        # GeGLU uses GELU activation
        return GLUFeedForward(d_model, d_ff, dropout, activation="gelu")  # FEATURE
    elif ffn_type == "moe":
        return MixtureOfExperts(
            d_model, d_ff,
            num_experts=kwargs.get("num_experts", 8),
            top_k=kwargs.get("top_k", 2),
            dropout=dropout,
            activation=activation,
            expert_type=kwargs.get("expert_type", "plain"),  # MOE STEP 1
        )  # FEATURE
    elif ffn_type == "moe_ds":
        return DeepSeekMoE(
            d_model, d_ff,
            num_experts=kwargs.get("num_experts", 16),
            top_k=kwargs.get("top_k", 3),
            num_shared=kwargs.get("num_shared", 1),
            dropout=dropout,
            activation=activation,
            expert_type=kwargs.get("expert_type", "plain"),  # MOE STEP 1
        )  # FEATURE
    else:
        raise ValueError(f"Unknown FFN type: {ffn_type}")


# Test function
def test_ffn():
    """
    Test different FFN implementations.

    This function helps students verify their implementations.
    """
    batch_size, seq_len, d_model, d_ff = 2, 10, 64, 256

    x = torch.randn(batch_size, seq_len, d_model)

    print("Testing Feed-Forward Networks:")
    print(f"Input shape: {x.shape}\n")

    # Test standard FFN
    ffn_standard = PositionWiseFeedForward(d_model, d_ff)
    out_standard = ffn_standard(x)
    print(f"Standard FFN output shape: {out_standard.shape}")

    # Test GLU FFN
    ffn_glu = GLUFeedForward(d_model, d_ff)
    out_glu = ffn_glu(x)
    print(f"GLU FFN output shape: {out_glu.shape}")

    # Test MoE FFN
    ffn_moe = MixtureOfExperts(d_model, d_ff, num_experts=4, top_k=2)
    out_moe = ffn_moe(x)
    print(f"MoE FFN output shape: {out_moe.shape}")

    # Count parameters
    def count_params(model):
        return sum(p.numel() for p in model.parameters())

    print(f"\nParameter counts:")
    print(f"Standard FFN: {count_params(ffn_standard):,}")
    print(f"GLU FFN: {count_params(ffn_glu):,}")
    print(f"MoE FFN: {count_params(ffn_moe):,}")
