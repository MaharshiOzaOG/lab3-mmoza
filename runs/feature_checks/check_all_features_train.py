"""Quick check: every feature switch builds, trains a few steps (loss goes down), and KV-cache generate works."""
import torch
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
data = torch.randint(3, 500, (8, 65), device=device)   # small random batch, learned by heart

setups = {
    "baseline": dict(),
    "rmsnorm": dict(norm_type="rmsnorm"),
    "swiglu": dict(ffn_type="swiglu", activation="silu"),
    "geglu": dict(ffn_type="geglu"),
    "glu": dict(ffn_type="glu"),
    "rope": dict(pos_encoding_type="rope"),
    "learned_pos": dict(pos_encoding_type="learned"),
    "gqa": dict(attention_type="gqa", num_kv_heads=2),
    "post_norm": dict(norm_position="post"),
    "moe": dict(ffn_type="moe", num_experts=4, top_k_experts=2),
    "moe_ds": dict(ffn_type="moe_ds", num_experts=8, top_k_experts=2),
    "llama_style": dict(norm_type="rmsnorm", ffn_type="swiglu", activation="silu", pos_encoding_type="rope",
                        attention_type="gqa", num_kv_heads=2),
}
for name, extra in setups.items():
    cfg = ModelConfig(vocab_size=512, d_model=128, num_layers=2, num_heads=4, d_ff=256, max_seq_len=64, dropout=0.0, **extra)
    model = TransformerLanguageModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for step in range(30):
        with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            logits, _ = model(data[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 512), data[:, 1:].reshape(-1))
        aux = sum(getattr(layer.ffn, "aux_loss", 0.0) for layer in model.layers)
        (loss + 0.01 * aux).backward()
        opt.step(); opt.zero_grad()
        losses.append(loss.item())
    a = model.generate(data[:1, :10], 70, do_sample=False, use_cache=False)
    b = model.generate(data[:1, :10], 70, do_sample=False, use_cache=True)
    s = model.generate(data[:1, :10], 20, top_k=50, top_p=0.9)
    same = torch.equal(a, b)
    print(f"{name:12s} loss {losses[0]:.2f} -> {losses[-1]:.2f}   cache==no-cache: {same}   top-p sample ok: {s.shape[1] == 30}")
    assert losses[-1] < losses[0] * 0.7 and same
print("PASS")
