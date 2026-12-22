"""QWEN: run Qwen3-1.7B's real weights inside MY transformer code (src\\model, src\\components).

What this file adds (everything else is my own code):
  qwen_config()      Qwen's config.json -> my ModelConfig
  load_my_qwen()     builds MY TransformerLanguageModel and copies Qwen's weights into it (name mapping)
  QwenTokenizer      Qwen's own tokenizer + the chat format it was trained on
  HFQwen4bit         Hugging Face's Qwen3 in 4-bit on the graphics card (the reference / fast version)

break_it (for the break-it test) removes one fix on purpose:
  "no_qk_norm"    QK-norm switched off
  "rope_10000"    RoPE base 10000 (my old default) instead of 1,000,000
  "swap_up_gate"  up and gate matrices loaded the wrong way round
"""
import json
from pathlib import Path

import torch

from .components import RotaryPositionalEmbedding
from .model.config import ModelConfig
from .model.language_model import TransformerLanguageModel

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen3-1.7B"
if not (DEFAULT_DIR / "config.json").exists():   # only the saved 4-bit copy downloaded: take config + tokenizer from there
    DEFAULT_DIR = DEFAULT_DIR.parent / "Qwen3-1.7B-4bit-mine"
MAX_LEN = 4096          # cap for prompt + thinking + answer (about 3,000 words). KV cache ~460 MB, fits the 4 GB card in 4-bit.


def qwen_config(model_dir=DEFAULT_DIR, max_seq_len=MAX_LEN) -> ModelConfig:
    q = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    assert q["hidden_size"] // q["num_attention_heads"] == q["head_dim"], "my code needs head_dim = d_model / num_heads"
    return ModelConfig(
        vocab_size=q["vocab_size"],                 # 151,936
        d_model=q["hidden_size"],                   # 2048
        max_seq_len=max_seq_len,                    # 2048 (my cap; Qwen itself allows 40,960)
        num_layers=q["num_hidden_layers"],          # 28
        num_heads=q["num_attention_heads"],         # 16
        d_ff=q["intermediate_size"],                # 6144
        dropout=0.0,
        attention_type="gqa",
        num_kv_heads=q["num_key_value_heads"],      # 8
        pos_encoding_type="rope",
        norm_type="rmsnorm",
        norm_position="pre",
        ffn_type="swiglu",
        activation="silu",
        pad_token_id=151643,                        # <|endoftext|>
        bos_token_id=151643,
        eos_token_id=151645,                        # <|im_end|>
        tie_word_embeddings=q["tie_word_embeddings"],
        rope_base=q["rope_theta"],                  # 1,000,000
        qk_norm=True,
    )


def _read_qwen_weights(model_dir):
    from safetensors.torch import load_file
    w = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        w.update(load_file(str(f)))
    return w


def load_my_qwen(model_dir=DEFAULT_DIR, max_seq_len=MAX_LEN, break_it=None, device="cpu", dtype=torch.float32):
    cfg = qwen_config(model_dir, max_seq_len)
    if break_it == "no_qk_norm":
        cfg.qk_norm = False
    if break_it == "rope_10000":
        cfg.rope_base = 10000.0
    init = TransformerLanguageModel._init_weights           # skip random init: every weight is overwritten below
    TransformerLanguageModel._init_weights = lambda self, module: None
    try:
        model = TransformerLanguageModel(cfg)
    finally:
        TransformerLanguageModel._init_weights = init
    q = _read_qwen_weights(model_dir)

    mine = {}
    mine["token_embedding.weight"] = q["model.embed_tokens.weight"]
    mine["final_norm.weight"] = q["model.norm.weight"]
    for i in range(cfg.num_layers):
        a, m = f"model.layers.{i}.", f"layers.{i}."
        mine[m + "norm1.weight"] = q[a + "input_layernorm.weight"]
        mine[m + "norm3.weight"] = q[a + "post_attention_layernorm.weight"]
        mine[m + "self_attention.q_proj.weight"] = q[a + "self_attn.q_proj.weight"]
        mine[m + "self_attention.k_proj.weight"] = q[a + "self_attn.k_proj.weight"]
        mine[m + "self_attention.v_proj.weight"] = q[a + "self_attn.v_proj.weight"]
        mine[m + "self_attention.out_proj.weight"] = q[a + "self_attn.o_proj.weight"]
        if cfg.qk_norm:
            mine[m + "self_attention.q_norm.weight"] = q[a + "self_attn.q_norm.weight"]
            mine[m + "self_attention.k_norm.weight"] = q[a + "self_attn.k_norm.weight"]
        up, gate = q[a + "mlp.up_proj.weight"], q[a + "mlp.gate_proj.weight"]   # (6144, 2048) each
        if break_it == "swap_up_gate":
            up, gate = gate, up
        mine[m + "ffn.linear1.weight"] = torch.cat([up, gate], dim=0)  # (12288, 2048): x1 = up half, x2 = gate half
        mine[m + "ffn.linear2.weight"] = q[a + "mlp.down_proj.weight"]
    del q

    # My Linear layers have biases, Qwen has none: biases = 0 gives the same maths.
    state = model.state_dict()
    for name, t in state.items():
        if name.endswith(".bias"):
            mine[name] = torch.zeros_like(t)
    for name, t in model.named_buffers():          # my own RoPE table (inv_freq): computed, not loaded
        if name in state:
            mine[name] = t
    if cfg.tie_word_embeddings:
        mine["lm_head.weight"] = mine["token_embedding.weight"]
    missing = set(state) - set(mine)
    extra = set(mine) - set(state)
    assert not missing and not extra, f"name mapping wrong. missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}"
    model.load_state_dict({k: v.float() for k, v in mine.items()})
    return model.to(device=device, dtype=dtype).eval()


def load_my_qwen_4bit(model_dir=DEFAULT_DIR, max_seq_len=MAX_LEN):
    """MY model on the graphics card, small enough for 4 GB (~1.5 GB).
    The 6 big Linear layers in every block (q, k, v, out, linear1, linear2) become 4-bit (NF4, bitsandbytes):
    each weight is stored as 4 bits + one scale per 64 weights, and turned back into bfloat16 for each matmul.
    Everything else (embedding/output head, RMSNorms, QK-norm, RoPE table) stays bfloat16.
    bfloat16, not float16: Qwen has a few very large hidden values; x**2 in RMSNorm would overflow float16."""
    import bitsandbytes as bnb
    import torch.nn as nn

    model = load_my_qwen(model_dir, max_seq_len)            # float32 on the CPU first (6.8 GB RAM, for a moment)
    for layer in model.layers:
        for parent in (layer.self_attention, layer.ffn):
            for name, lin in list(parent.named_children()):
                if not isinstance(lin, nn.Linear):
                    continue
                q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=False,   # Qwen has no biases (mine are 0)
                                      compute_dtype=torch.bfloat16, quant_type="nf4")
                q.weight = bnb.nn.Params4bit(lin.weight.data.to(torch.bfloat16), requires_grad=False, quant_type="nf4")
                setattr(parent, name, q)                    # same name, so my forward code is unchanged
    model = model.to(torch.bfloat16)                        # the parts that stay 16-bit
    model = model.to("cuda")                                # moving Params4bit to the GPU is what packs them to 4 bits
    return OnGPU(model.eval())


# ---- SAVED 4-bit copy (models\Qwen3-1.7B-4bit-mine, ~1.3 GB): same numbers as above, no 3.8 GB download ----
# Made once by scripts\qwen_save_4bit.py (which also proves the logits are identical).
FOUR_BIT_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen3-1.7B-4bit-mine"
FOUR_BIT_FILE = "model_4bit_mine.safetensors"
_COPY_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "vocab.json", "merges.txt", "LICENSE"]


def load_my_qwen_4bit_saved(dir4=FOUR_BIT_DIR, max_seq_len=MAX_LEN):
    """MY model with the SAVED 4-bit weights: build the empty model, swap in empty 4-bit layers, fill them."""
    import bitsandbytes as bnb
    import torch.nn as nn
    from safetensors.torch import load_file

    cfg = qwen_config(dir4, max_seq_len)
    init = TransformerLanguageModel._init_weights
    TransformerLanguageModel._init_weights = lambda self, module: None
    try:
        model = TransformerLanguageModel(cfg)
    finally:
        TransformerLanguageModel._init_weights = init
    model = model.to(torch.bfloat16)                        # the parts that stay 16-bit (before the 4-bit swap)
    sd = load_file(str(Path(dir4) / FOUR_BIT_FILE))
    for i, layer in enumerate(model.layers):
        for part, parent in (("self_attention", layer.self_attention), ("ffn", layer.ffn)):
            for name, lin in list(parent.named_children()):
                if not isinstance(lin, nn.Linear):
                    continue
                q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=False,
                                      compute_dtype=torch.bfloat16, quant_type="nf4", device="meta")
                p = f"layers.{i}.{part}.{name}.weight"
                stats = {k[len(p) + 1:]: sd.pop(k) for k in list(sd) if k.startswith(p + ".")}
                q.weight = bnb.nn.Params4bit.from_prequantized(sd.pop(p), stats, device="cuda", module=q)
                setattr(parent, name, q)
    if cfg.tie_word_embeddings:
        sd["lm_head.weight"] = sd["token_embedding.weight"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not isinstance(model.get_submodule(k.rsplit(".", 1)[0]), bnb.nn.Linear4bit)]
    assert not missing and not unexpected, f"saved 4-bit file does not match. missing={missing[:5]} extra={unexpected[:5]}"
    return OnGPU(model.to("cuda").eval())


def load_qwen_4bit_any(max_seq_len=MAX_LEN):
    """Saved 4-bit copy if it is there, else quantize the full weights now."""
    if (FOUR_BIT_DIR / FOUR_BIT_FILE).exists():
        return load_my_qwen_4bit_saved(FOUR_BIT_DIR, max_seq_len)
    return load_my_qwen_4bit(DEFAULT_DIR, max_seq_len)


class OnGPU:
    """Lets the scripts and the chat page call a GPU model with CPU token ids, like the CPU model:
    ids go to the GPU, logits come back to the CPU as float32. The KV cache stays on the GPU."""

    def __init__(self, model):
        self.model, self.config = model, model.config

    def to(self, *a, **k):
        return self

    def eval(self):
        return self

    CHUNK = 256   # long prompts go in 256-token pieces through the KV cache. Without this, a 3,600-token prompt
                  # makes 3,600 x 151,936 scores at once (2+ GB) and the 4 GB card overflows.

    @torch.no_grad()
    def __call__(self, input_ids, past_kvs=None, use_cache=False):
        ids = input_ids.to("cuda")
        logits = []
        for s in range(0, ids.size(1), self.CHUNK):
            out = self.model(ids[:, s:s + self.CHUNK], past_kvs=past_kvs, use_cache=True)
            logits.append(out[0].cpu().float())          # to the CPU first, then float32: no big float32 copy on the GPU
            past_kvs = out[2]
            del out
        logits = torch.cat(logits, dim=1)
        return (logits, None, past_kvs) if use_cache else (logits, None)


class QwenTokenizer:
    """Qwen's tokenizer (151,936 tokens) and its chat format."""
    IM_END = 151645
    END_OF_TEXT = 151643

    def __init__(self, model_dir=DEFAULT_DIR):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.bos_token_id = None                 # Qwen uses no start token
        self.stop_ids = {self.IM_END, self.END_OF_TEXT}

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @staticmethod
    def chat_prompt(question, think=True):
        """The exact text Qwen3 was trained on. Thinking off = an empty <think></think> block is pre-filled."""
        p = f"<|im_start|>user\n{question.strip()}<|im_end|>\n<|im_start|>assistant\n"
        if not think:
            p += "<think>\n\n</think>\n\n"
        return p


class _Cfg:
    def __init__(self, max_seq_len):
        self.max_seq_len, self.ffn_type, self.eos_token_id = max_seq_len, "dense", QwenTokenizer.IM_END


class HFQwen4bit:
    """Hugging Face's Qwen3 in 4-bit on the graphics card. Called like my model:
    model(ids, past_kvs=..., use_cache=True) -> (logits, None, past)."""

    def __init__(self, model_dir=DEFAULT_DIR, max_seq_len=MAX_LEN):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.m = AutoModelForCausalLM.from_pretrained(str(model_dir), quantization_config=bnb, device_map="cuda:0",
                                                      use_kernels=False).eval()  # no downloaded speed-up kernels (need triton)
        self.config = _Cfg(max_seq_len)

    def to(self, *a, **k):
        return self

    def eval(self):
        return self

    @torch.no_grad()
    def __call__(self, input_ids, past_kvs=None, use_cache=True):
        out = self.m(input_ids=input_ids.to("cuda:0"), past_key_values=past_kvs, use_cache=True)
        return out.logits.float().cpu(), None, out.past_key_values
