"""
Transformer Language Model

Required baseline scope in this file:
- token embeddings
- one positional-encoding path
- decoder stack
- final LM head
- forward pass for next-token prediction

Optional extension in this file:
- RoPE integration
- extra architecture variants beyond the baseline path
- more advanced generation helpers
"""

from typing import Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..components import (
    LearnedPositionalEmbedding,
    RotaryPositionalEmbedding,
    SinusoidalPositionalEncoding,
    TransformerDecoderLayer,
    create_causal_mask,
    create_padding_mask,
)
from .config import ModelConfig


class TransformerLanguageModel(nn.Module):
    """
    Transformer-based Language Model.

    This is a decoder-only transformer model for autoregressive language modeling.
    It predicts the next token given the previous tokens.

    Architecture:
    1. Token Embedding
    2. Positional Encoding
    3. Stack of Transformer Decoder Layers
    4. Output Layer (projects to vocabulary)

    Args:
        config: Model configuration
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config  # [study] keeps the config so other methods can use it

        # TODO: Create token embedding layer
        # This converts token IDs to dense vectors
        # Hint: Use nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)  # STUDENT TODO  # [study] token id → a vector of 384 numbers (d_model); a table of 8192 (vocab_size) rows

        # TODO: Create positional encoding based on config
        # Hint: Check config.pos_encoding_type and create the appropriate module
        if config.pos_encoding_type == "sinusoidal":  # [study] our config says "sinusoidal": a fixed pattern that tells each token its position
            self.pos_encoding = SinusoidalPositionalEncoding(d_model=config.d_model, max_len=config.max_seq_len, dropout=config.dropout) # STUDENT TODO
        elif config.pos_encoding_type == "rope":
            # RoPE is applied in attention, so we just store it
            self.pos_encoding = RotaryPositionalEmbedding(dim=config.head_dim, max_len=config.max_seq_len, base=config.rope_base)  # STUDENT TODO (use head_dim)  # FEATURE: one table shared by every layer; rotates q, k per head (head_dim = d_model / num_heads)
        elif config.pos_encoding_type == "learned":
            self.pos_encoding = LearnedPositionalEmbedding(max_len=config.max_seq_len, d_model=config.d_model)  # STUDENT TODO  # FEATURE
        else:
            raise ValueError(f"Unknown pos_encoding_type: {config.pos_encoding_type}")

        # TODO: Create stack of transformer decoder layers
        # Hint: Use nn.ModuleList with TransformerDecoderLayer for each layer
        self.layers = nn.ModuleList(  # [study] 6 (num_layers) decoder layers, each built from the config values
                                    [
                                        TransformerDecoderLayer(
                                            d_model=config.d_model,
                                            num_heads=config.num_heads,
                                            d_ff=config.d_ff,
                                            dropout=config.dropout,
                                            activation=config.activation,
                                            norm_type=config.norm_type,
                                            norm_position=config.norm_position,
                                            attention_type=config.attention_type,
                                            num_kv_heads=config.num_kv_heads,
                                            ffn_type=config.ffn_type,
                                            use_cross_attention=False,
                                            num_experts=config.num_experts,  # FEATURE: only used when ffn_type is "moe" / "moe_ds"
                                            top_k_experts=config.top_k_experts,
                                            num_shared_experts=config.num_shared_experts,  # MOE STEP 1
                                            expert_type=config.expert_type,
                                            qk_norm=config.qk_norm,  # QWEN
                                        )
                                        for _ in range(config.num_layers)
                                    ])  # STUDENT TODO

        # TODO: Create final layer normalization
        # Hint: Use LayerNorm or RMSNorm based on config.norm_type
        if config.norm_type == "layernorm":  # [study] norm after the last layer; our config: "layernorm"
            from ..components import LayerNorm
            self.final_norm = LayerNorm(config.d_model)  # STUDENT TODO
        elif config.norm_type == "rmsnorm":
            from ..components import RMSNorm
            self.final_norm = RMSNorm(config.d_model)  # STUDENT TODO  # FEATURE

        # TODO: Create output projection layer (language modeling head)
        # This projects from d_model to vocab_size
        # Hint: Use nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)  # STUDENT TODO  # [study] output head: 384 numbers → 8192 scores, one per token in the vocabulary

        # TODO: Tie input and output embeddings if specified
        # This shares weights between token embedding and output projection
        # It reduces parameters and often improves performance
        if config.tie_word_embeddings:
            # STUDENT TODO: Set self.lm_head.weight = self.token_embedding.weight
            self.lm_head.weight = self.token_embedding.weight  # STUDENT TODO  # [study] tie_word_embeddings = true: the output head reuses the embedding table's weights

        # Initialize weights
        self.apply(self._init_weights)  # [study] runs _init_weights on every part; right now that function is only `pass` (TODO), so it does nothing  (backup: now filled in)

    def _init_weights(self, module):
        """
        Initialize weights using Xavier/Glorot initialization.

        This is called automatically for all modules via self.apply().
        """
        if isinstance(module, nn.Linear):
            # TODO: Initialize linear layer weights
            # Hint: Use torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # BACKUP FIX: was `pass`, so weights kept PyTorch's default init
            if module.bias is not None:
                # TODO: Initialize bias to zero
                # Hint: Use torch.nn.init.zeros_(module.bias)
                nn.init.zeros_(module.bias)  # BACKUP FIX: biases start at 0
        elif isinstance(module, nn.Embedding):
            # TODO: Initialize embedding weights
            # Hint: Use torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # BACKUP FIX: small random start for every token vector
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()  # BACKUP FIX: the padding token's vector stays all zeros

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        past_kvs: Optional[list] = None,
        use_cache: bool = False,
    ):
        """
        Forward pass of the language model.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Optional attention mask of shape (batch_size, seq_len)
                           1 for tokens to attend to, 0 for padding tokens
            return_hidden_states: Whether to return hidden states from all layers
            past_kvs: Optional KV cache: a list with one (K, V) per layer from earlier steps
            use_cache: If True, also return the updated KV cache

        Returns:
            logits: Output logits of shape (batch_size, seq_len, vocab_size)
            hidden_states: Optional list of hidden states from each layer
            presents (only if use_cache): list of (K, V), one per layer
        """
        batch_size, seq_len = input_ids.shape
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)  # FEATURE: tokens already in the cache

        # TODO: Get token embeddings
        # Hint: self.token_embedding(input_ids)
        # Shape: (batch_size, seq_len, d_model)
        x = self.token_embedding(input_ids) # STUDENT TODO
        if self.config.pos_encoding_type == "sinusoidal":
            x = x * math.sqrt(self.config.d_model)  # BACKUP FIX: token vectors start tiny (std 0.02) and the sine/cosine signal is up to 1,
                                                     #   so without this the model barely sees which token it is (smoke val loss 5.67 -> 4.16)

        # TODO: Apply positional encoding
        # The method depends on the type of positional encoding
        if self.config.pos_encoding_type in ["sinusoidal", "learned"]:
            # For sinusoidal and learned, we add the encoding to embeddings
            # Hint: x = self.pos_encoding(x)
            x = self.pos_encoding(x, start_pos=past_len)  # STUDENT TODO  # FEATURE: start_pos so a cached step gets its real position, not 0
        # For RoPE, we'll apply it inside the attention mechanism
        rope = self.pos_encoding if self.config.pos_encoding_type == "rope" else None  # FEATURE: handed to every layer

        # TODO: Create causal mask for autoregressive generation
        # Hint: Use create_causal_mask(seq_len, input_ids.device)
        causal_mask = create_causal_mask(seq_len, input_ids.device, past_len=past_len)  # STUDENT TODO  # FEATURE: (1, 1, seq_len, past_len + seq_len)

        # TODO: Combine causal mask with padding mask if provided
        if attention_mask is not None:
            assert past_len == 0, "padding + KV cache is not supported in this simple version"  # FEATURE
            # Create padding mask
            # Hint: Use create_padding_mask(input_ids, self.config.pad_token_id)
            # Or use the provided attention_mask
            padding_mask = create_padding_mask(input_ids, self.config.pad_token_id)  # STUDENT TODO

            # Combine masks: both causal and padding must be satisfied
            # Hint: Use element-wise multiplication or logical AND
            # Shape: (batch_size, 1, seq_len, seq_len)
            mask = causal_mask * padding_mask  # STUDENT TODO
        else:
            mask = causal_mask

        # Store hidden states if requested
        hidden_states = [] if return_hidden_states else None
        presents = [] if use_cache else None  # FEATURE: the new KV cache, one (K, V) per layer

        # TODO: Pass through transformer layers
        for i, layer in enumerate(self.layers):
            if return_hidden_states:
                hidden_states.append(x)

            # Apply RoPE if using rotary positional encoding
            if self.config.pos_encoding_type == "rope":
                # RoPE is applied inside the attention mechanism
                # We need to pass it to the layer somehow
                # For simplicity, we'll modify the layer to handle RoPE internally
                # STUDENT TODO: Think about how to integrate RoPE with attention
                pass  # FEATURE: done by passing rope=... into the layer below

            # TODO: Apply transformer layer
            # Hint: x = layer(x, self_attn_mask=mask)
            layer_past = None if past_kvs is None else past_kvs[i]  # FEATURE: this layer's saved (K, V)
            out = layer(x, self_attn_mask=mask, rope=rope, start_pos=past_len,
                        past_kv=layer_past, use_cache=use_cache)  # STUDENT TODO  # FEATURE: rope + cache arguments added
            if use_cache:
                x, present = out
                presents.append(present)
            else:
                x = out

        # TODO: Apply final layer normalization
        # Hint: x = self.final_norm(x)
        x = self.final_norm(x)  # STUDENT TODO

        # TODO: Project to vocabulary
        # Hint: logits = self.lm_head(x)
        # Shape: (batch_size, seq_len, vocab_size)
        logits = self.lm_head(x)  # STUDENT TODO

        if use_cache:
            return logits, hidden_states, presents  # FEATURE
        return logits, hidden_states

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        This is a simple generation method. Students will implement more sophisticated
        generation strategies in the generation module.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k tokens
            top_p: If set, only sample from top p probability mass
            do_sample: Whether to sample or use greedy decoding
            use_cache: If True, keep each layer's K and V so every new step
                       only runs the ONE new token through the model (KV cache)

        Returns:
            Generated token IDs of shape (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        generated = input_ids
        past = None  # FEATURE: the KV cache (None = empty)
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)  # BACKUP FIX: rows that already wrote EOS
        max_len = self.config.max_seq_len  # FEATURE: the model only knows positions 0 .. max_len-1

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # TODO: Get logits for the last token
                # Hint: Forward pass, then take logits[:, -1, :]
                if not use_cache:
                    logits, _ = self(generated[:, -max_len:])  # STUDENT TODO  # FEATURE: whole sequence again, cut to the last max_len tokens
                else:
                    if past is None:
                        step_input = generated[:, -max_len:]  # FEATURE: first step ("prefill"): the whole prompt
                    else:
                        step_input = generated[:, -1:]  # FEATURE: later steps: ONLY the newest token, shape (B, 1)
                    logits, _, past = self(step_input, past_kvs=past, use_cache=True)
                    if past[0][0].size(2) >= max_len:  # FEATURE: positions ran out: drop the cache,
                        past = None                     # the next step re-reads the last max_len tokens
                logits = logits[:, -1, :]  # STUDENT TODO (select last token)

                # TODO: Apply temperature
                # Hint: logits = logits / temperature
                logits = logits / temperature  # STUDENT TODO

                # TODO: Apply top-k filtering if specified
                if top_k is not None:
                    # Keep only top k logits, set others to -inf
                    # Hint: Use torch.topk()
                    top_k_values, _ = torch.topk(logits, top_k, dim=-1)
                    min_top_k = top_k_values[:, -1].unsqueeze(-1)
                    logits = torch.where(
                                            logits < min_top_k,
                                            torch.full_like(logits, float("-inf")),
                                            logits,
                                        )  # STUDENT TODO

                # TODO: Apply top-p (nucleus) filtering if specified
                if top_p is not None:
                    # Keep only tokens with cumulative probability <= top_p
                    # This is more complex, students will implement in generation module
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)  # FEATURE: best token first
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)   # running total of probability
                    remove = cumulative_probs > top_p          # True = outside the top_p mass
                    remove[..., 1:] = remove[..., :-1].clone()  # shift right: keep the token that crosses top_p
                    remove[..., 0] = False                      # always keep the best token
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)  # back to vocab order

                # TODO: Sample next token
                if do_sample:
                    # Sample from the distribution
                    # Hint: Use F.softmax() and torch.multinomial()
                    probs = F.softmax(logits, dim=-1)  # STUDENT TODO
                    next_token = torch.multinomial(probs, num_samples=1)  # STUDENT TODO
                else:
                    # Greedy decoding: take the most likely token
                    # Hint: Use torch.argmax()
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)  # STUDENT TODO

                # TODO: Append next token to generated sequence
                # Hint: Use torch.cat([generated, next_token.unsqueeze(-1)], dim=-1)
                generated = torch.cat([generated, next_token], dim=-1)  # STUDENT TODO

                # TODO: Check for EOS token
                # If all sequences have generated EOS, stop
                finished |= next_token.squeeze(-1) == self.config.eos_token_id  # BACKUP FIX: remember every row that wrote EOS
                if finished.all():  # BACKUP FIX: stop when EVERY row has written EOS (before: only if all wrote it at the same step)
                    break

        return generated

    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Get the number of parameters in the model.

        Args:
            non_embedding: If True, exclude embedding parameters

        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_embedding.weight.numel()
        return n_params

    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float) -> float:
        """
        Estimate model flops utilization (MFU).

        This helps students understand the computational efficiency of their model.

        Args:
            fwdbwd_per_iter: Number of forward-backward passes per iteration
            dt: Time per iteration in seconds

        Returns:
            MFU as a fraction of peak FLOPS
        """
        # Estimate FLOPs per token
        # This is a rough estimate based on the model architecture
        N = self.get_num_params()
        L, H, Q, T = (
            self.config.num_layers,
            self.config.num_heads,
            self.config.d_model // self.config.num_heads,
            self.config.max_seq_len,
        )

        # Approximate FLOPs per token (forward pass)
        # Attention: 2 * 2 * L * H * Q * T (QK^T and attention * V)
        # FFN: 2 * 2 * L * d_model * d_ff
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T * fwdbwd_per_iter * 3  # 3x for backward
        flops_per_iter = flops_per_fwdbwd
        flops_achieved = flops_per_iter / dt

        # Get peak FLOPS for the device (rough estimate)
        # A100: ~312 TFLOPS (fp16), V100: ~125 TFLOPS (fp16), T4: ~65 TFLOPS (fp16)
        # For CPU or unknown GPU, use a conservative estimate
        flops_promised = 65e12  # 65 TFLOPS (T4 GPU)

        mfu = flops_achieved / flops_promised
        return mfu


# Test function
def test_language_model():
    """
    Test the language model implementation.

    This function helps students verify their implementation.
    """
    from .config import get_small_config

    config = get_small_config()
    model = TransformerLanguageModel(config)

    print("Testing Transformer Language Model:")
    print(f"Configuration: {config.to_dict()}\n")

    # Test forward pass
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"Input shape: {input_ids.shape}")

    logits, hidden_states = model(input_ids, return_hidden_states=True)
    print(f"Output logits shape: {logits.shape}")
    print(f"Number of hidden states: {len(hidden_states)}")

    # Test generation
    print("\nTesting generation:")
    prompt = torch.randint(0, config.vocab_size, (1, 5))
    generated = model.generate(prompt, max_new_tokens=10, do_sample=False)
    print(f"Prompt shape: {prompt.shape}")
    print(f"Generated shape: {generated.shape}")

    # Model statistics
    print(f"\nModel statistics:")
    print(f"Total parameters: {model.get_num_params():,}")
    print(f"Non-embedding parameters: {model.get_num_params(non_embedding=True):,}")
