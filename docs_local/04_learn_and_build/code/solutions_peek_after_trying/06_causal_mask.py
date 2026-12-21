def create_causal_mask(seq_len: int, device: torch.device, past_len: int = 0) -> torch.Tensor:
    """(1, 1, seq_len, past_len + seq_len). New token i sits at absolute position past_len + i,
    so it may see every cached position plus new positions <= i."""
    mask = torch.tril(torch.ones((seq_len, past_len + seq_len), device=device), diagonal=past_len)
    return mask.view(1, 1, seq_len, past_len + seq_len)
