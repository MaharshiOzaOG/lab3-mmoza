import time, torch
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

torch.manual_seed(0)
for kind in [dict(), dict(pos_encoding_type="rope"), dict(attention_type="gqa", num_kv_heads=2)]:
    cfg = ModelConfig(vocab_size=8192, d_model=384, num_layers=6, num_heads=6, d_ff=1536, max_seq_len=512, **kind)
    model = TransformerLanguageModel(cfg).eval()
    prompt = torch.randint(3, 8192, (1, 32))

    # 1) logits: one cached step == full recompute
    full, _ = model(prompt)
    _, _, past = model(prompt[:, :-1], use_cache=True)
    step, _, _ = model(prompt[:, -1:], past_kvs=past, use_cache=True)
    assert torch.allclose(step[:, -1], full[:, -1], atol=1e-4), "cached logits differ"

    # 2) greedy text: token-for-token identical, and faster
    t = time.perf_counter(); a = model.generate(prompt, 200, do_sample=False, use_cache=False); t_no = time.perf_counter() - t
    t = time.perf_counter(); b = model.generate(prompt, 200, do_sample=False, use_cache=True);  t_kv = time.perf_counter() - t
    assert torch.equal(a, b), "greedy outputs differ"
    print(f"{kind or 'baseline'}: identical 200 tokens   no cache {t_no:.2f}s   cache {t_kv:.2f}s   x{t_no / t_kv:.1f}")

    # 3) past max_seq_len (window slides) it must still match
    long = torch.randint(3, 8192, (1, 500))
    assert torch.equal(model.generate(long, 30, do_sample=False, use_cache=False),
                       model.generate(long, 30, do_sample=False, use_cache=True))
print("PASS")
