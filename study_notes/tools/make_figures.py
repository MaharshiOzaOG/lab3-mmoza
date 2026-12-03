#!/usr/bin/env python3
"""
Regenerate every figure in study_notes/figures/ from the REAL code + checkpoint.

Run from the repository root:
    python study_notes/tools/make_figures.py

What it uses
- submission/best_model.pt  (the checkpoint that is in the repo; it carries its
  own model_config inside checkpoint["config"]["model_config"])
- submission/tokenizer.json (the byte-level BPE tokenizer, 8192 tokens)
- the real classes from src/ (nothing is re-implemented here, we only call
  the lab code and record what it produces)
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.dataloader import collate_fn  # noqa: E402
from src.model.config import ModelConfig  # noqa: E402
from src.model.language_model import TransformerLanguageModel  # noqa: E402
from src.components.attention import create_causal_mask, create_padding_mask  # noqa: E402
from src.tokenizer.loading import load_tokenizer  # noqa: E402
from src.training.scheduler import create_scheduler  # noqa: E402

OUT = ROOT / "study_notes" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Style (one palette for every figure)
# ----------------------------------------------------------------------------
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
PINK, DGREEN, PURPLE, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN, PURPLE, RED]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#a9cdf3", "#257de0", "#0b3d75"])
DIV = LinearSegmentedColormap.from_list("div", ["#b4470f", "#f47230", "#f2f2f2", "#257de0", "#0b3d75"])

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 160,
    }
)


def save(fig, name: str):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def subtitle(ax, text: str):
    # re-set the title with extra padding so the grey subtitle fits underneath it
    ax.set_title(ax.get_title(loc="left"), pad=26, loc="left")
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")


# ----------------------------------------------------------------------------
# Load the real artifacts
# ----------------------------------------------------------------------------
print("Loading tokenizer + checkpoint ...")
tok = load_tokenizer(str(ROOT / "submission" / "tokenizer.json"))
ckpt = torch.load(ROOT / "submission" / "best_model.pt", map_location="cpu", weights_only=False)
cfg = ModelConfig.from_dict(ckpt["config"]["model_config"])
model = TransformerLanguageModel(cfg)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
torch.manual_seed(0)
print(f"  model: d_model={cfg.d_model} layers={cfg.num_layers} heads={cfg.num_heads} "
      f"norm_position={cfg.norm_position} params={model.get_num_params():,}")

SENT = "Once upon a time, there was a little cat named Tom. Tom liked to play in the park."


def pieces(ids):
    return [tok.id_to_token[i].replace("Ġ", "␣").replace("Ċ", "⏎") for i in ids]


# ----------------------------------------------------------------------------
# 1. Tokenization: text -> pieces -> ids
# ----------------------------------------------------------------------------
def fig_tokenization():
    ids = tok.encode(SENT, add_special_tokens=True)
    labs = pieces(ids)
    fig, ax = plt.subplots(figsize=(12.5, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    x, y = 0.5, 17.5
    row_h = 11
    for i, (t, idx) in enumerate(zip(labs, ids)):
        w = max(3.6, 1.05 * len(t) + 1.6)
        if x + w > 99.5:
            x, y = 0.5, y - row_h - 2.5
        special = idx in (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id)
        face = "#fdebe0" if special else "#e8f1fc"
        edge = ORANGE if special else BLUE
        ax.add_patch(FancyBboxPatch((x, y), w, row_h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=face, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + row_h * 0.64, t, ha="center", va="center", fontsize=10.5, color=INK,
                family="DejaVu Sans Mono")
        ax.text(x + w / 2, y + row_h * 0.22, str(idx), ha="center", va="center", fontsize=8.5, color=INK2)
        x += w + 0.7
    ax.set_title("Byte-level BPE: one sentence becomes " + str(len(ids)) + " integer IDs")
    subtitle(ax, "Blue = ordinary sub-word pieces (␣ marks a leading space). Orange = special tokens "
                 "added by encode(add_special_tokens=True). Small number = token ID.")
    save(fig, "02_tokenization.png")


# ----------------------------------------------------------------------------
# 2. Batch: shift-by-one, padding, attention mask (uses the real collate_fn)
# ----------------------------------------------------------------------------
STORIES = [
    "Tom saw a big red ball.",
    "Lily liked to play with her dog in the sun.",
    "The bird sang.",
    "Ben was sad, so his mom gave him a hug.",
]


def make_batch():
    batch = []
    for s in STORIES:
        ids = tok.encode(s, add_special_tokens=False)  # like the packed data (--no_add_special_tokens)
        t = torch.tensor(ids)
        batch.append((t[:-1], t[1:]))
    return collate_fn(batch, pad_token_id=tok.pad_token_id)


def fig_batch():
    inp, tgt, am = make_batch()
    B, T = inp.shape
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, mat, title, kind in [
        (axes[0], inp, "input_ids  (B, T)", "ids"),
        (axes[1], tgt, "target_ids  (B, T)  = input shifted left by 1", "ids"),
        (axes[2], am, "attention_mask  (B, T)", "mask"),
    ]:
        real = (mat != 0).numpy() if kind == "ids" else mat.numpy().astype(bool)
        ax.imshow(np.where(real, 1.0, 0.0), cmap=LinearSegmentedColormap.from_list("m", ["#f2f2f2", "#d6e7fa"]),
                  vmin=0, vmax=1, aspect="auto")
        for b in range(B):
            for t in range(T):
                v = int(mat[b, t])
                if kind == "ids":
                    txt = pieces([v])[0] if v != 0 else "PAD"
                    txt = txt[:6]
                    color = INK if v != 0 else "#9a9a9a"
                else:
                    txt, color = str(v), (INK if v else "#9a9a9a")
                ax.text(t, b, txt, ha="center", va="center", fontsize=7.2, color=color,
                        family="DejaVu Sans Mono")
        ax.set_xticks(range(T))
        ax.set_xticklabels([str(i) for i in range(T)], fontsize=7)
        ax.set_yticks(range(B))
        ax.set_yticklabels([f"ex {i}" for i in range(B)], fontsize=8)
        ax.set_xlabel("position t")
        ax.set_title(title, fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, T, 1), minor=True)
        ax.set_yticks(np.arange(-.5, B, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    fig.suptitle("What collate_fn hands to the model: 4 stories padded to the longest one "
                 f"(B={B}, T={T})", x=0.01, ha="left", fontsize=12.5, fontweight="semibold", color=INK)
    fig.tight_layout()
    save(fig, "03_batch_shift_pad_mask.png")


# ----------------------------------------------------------------------------
# 3. Packed dataset file layout (tokens.bin + offsets + lengths)
# ----------------------------------------------------------------------------
def fig_packed():
    examples = [tok.encode(s, add_special_tokens=False) for s in STORIES[:3]]
    fig, ax = plt.subplots(figsize=(12.5, 3.4))
    ax.axis("off")
    total = sum(len(e) for e in examples)
    ax.set_xlim(-1, total + 1)
    ax.set_ylim(-3.2, 3.4)
    x = 0
    for k, e in enumerate(examples):
        c = SERIES[k]
        for j, tid in enumerate(e):
            ax.add_patch(FancyBboxPatch((x + 0.06, 0), 0.88, 1.2, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=c, ec="white", lw=0, alpha=0.22 if j else 0.35))
            ax.text(x + 0.5, 0.6, str(tid), ha="center", va="center", fontsize=7, color=INK,
                    family="DejaVu Sans Mono", rotation=90)
            x += 1
        start = x - len(e)
        ax.annotate("", xy=(start + 0.05, 1.35), xytext=(start + 0.05, 2.5),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4))
        ax.text(start + 0.1, 2.65, f"example {k}: offset={start}, length={len(e)}", fontsize=9, color=INK,
                ha="left", va="bottom")
        ax.plot([start + 0.1, x - 0.1], [-0.25, -0.25], color=c, lw=2.2, solid_capstyle="round")
    ax.text(0, -1.0, "tokens.bin  =  every example's token IDs written back-to-back as uint16 "
                     "(no padding stored on disk).", fontsize=9.5, color=INK2)
    ax.text(0, -1.75, "offsets.npy / lengths.npy  =  where each example starts and how long it is.   "
                      "train_idx.npy / val_idx.npy  =  which example numbers belong to each split.",
            fontsize=9.5, color=INK2)
    ax.text(0, -2.5, "PackedTokenDataset.__getitem__(i) reads tokens[offset : offset+length] through np.memmap "
                     "(only the bytes it needs are paged in from disk).", fontsize=9.5, color=INK2)
    ax.set_title("The packed dataset on disk: one flat array + an index")
    save(fig, "03_packed_layout.png")


# ----------------------------------------------------------------------------
# 4. Sinusoidal positional encoding (the real registered buffer)
# ----------------------------------------------------------------------------
def fig_positional():
    pe = model.pos_encoding.pe[0].numpy()  # (max_len, d_model)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    im = ax.imshow(pe[:128, :128].T, aspect="auto", cmap=DIV, vmin=-1, vmax=1, origin="lower")
    ax.set_xlabel("position (token index)")
    ax.set_ylabel("embedding dimension")
    ax.set_title("pe buffer: first 128 positions × first 128 dims")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8)
    ax = axes[1]
    pos = np.arange(128)
    for k, d in enumerate([0, 8, 32, 96]):
        ax.plot(pos, pe[:128, d], color=SERIES[k], lw=2, label=f"dim {d}")
    ax.set_xlabel("position")
    ax.set_ylabel("value added to the embedding")
    ax.set_ylim(-1.25, 1.6)
    ax.grid(axis="y")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    ax.set_title("Each dimension is a sine/cosine of a different wavelength")
    fig.tight_layout()
    save(fig, "06_positional_encoding.png")


# ----------------------------------------------------------------------------
# 5. Masks: causal, padding, combined (real helper functions)
# ----------------------------------------------------------------------------
def fig_masks():
    ids = torch.tensor([[428, 444, 262, 396, 15, 0, 0, 0]])  # 5 real tokens + 3 pad
    T = ids.shape[1]
    causal = create_causal_mask(T, ids.device)[0, 0]
    padm = create_padding_mask(ids, 0)[0, 0, 0].float()
    combined = (create_causal_mask(T, ids.device) * create_padding_mask(ids, 0))[0, 0]
    labels = pieces(ids[0].tolist())
    labels = [lab if i != 0 else "PAD" for lab, i in zip(labels, ids[0].tolist())]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    panels = [
        (causal, "create_causal_mask(T)\nshape (1,1,T,T)"),
        (padm.unsqueeze(0).expand(T, T), "create_padding_mask(ids)\nshape (B,1,1,T), broadcast over rows"),
        (combined, "causal × padding\nshape (B,1,T,T)  → sent to every layer"),
    ]
    for ax, (m, title) in zip(axes, panels):
        ax.imshow(m.numpy(), cmap=LinearSegmentedColormap.from_list("m", ["#f2f2f2", BLUE]), vmin=0, vmax=1)
        for i in range(T):
            for j in range(T):
                ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.5 else "#9a9a9a")
        ax.set_xticks(range(T))
        ax.set_xticklabels(labels, rotation=55, fontsize=8, family="DejaVu Sans Mono")
        ax.set_yticks(range(T))
        ax.set_yticklabels(labels, fontsize=8, family="DejaVu Sans Mono")
        ax.set_xlabel("key j (who is looked at)")
        ax.set_ylabel("query i (who is looking)")
        ax.set_title(title, fontsize=10.5)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("1 = may attend, 0 = blocked (becomes −inf before softmax)", x=0.01, ha="left",
                 fontsize=12.5, fontweight="semibold", color=INK)
    fig.tight_layout()
    save(fig, "06_masks.png")


# ----------------------------------------------------------------------------
# Hooks: capture attention weights + intermediate activations
# ----------------------------------------------------------------------------
def run_with_captures(ids: torch.Tensor):
    attn, ffn_pre, norm_io = {}, {}, {}
    hooks = []
    for li, layer in enumerate(model.layers):
        def a_hook(mod, args, out, li=li):
            attn[li] = out[1].detach()
        hooks.append(layer.self_attention.attention.register_forward_hook(a_hook))

        def f_hook(mod, args, out, li=li):
            ffn_pre[li] = out.detach()
        hooks.append(layer.ffn.linear1.register_forward_hook(f_hook))

        def n_hook(mod, args, out, li=li):
            norm_io[li] = (args[0].detach(), out.detach())
        hooks.append(layer.norm1.register_forward_hook(n_hook))
    with torch.no_grad():
        logits, hidden = model(ids, return_hidden_states=True)
    for h in hooks:
        h.remove()
    return logits, hidden, attn, ffn_pre, norm_io


def fig_attention():
    ids = torch.tensor([tok.encode(SENT, add_special_tokens=False)])
    _, _, attn, _, _ = run_with_captures(ids)
    labs = pieces(ids[0].tolist())
    T = len(labs)
    L, H = cfg.num_layers, cfg.num_heads
    layers_to_show = [0, L - 1]
    fig, axes = plt.subplots(len(layers_to_show), H, figsize=(3.3 * H, 3.5 * len(layers_to_show)))
    for r, li in enumerate(layers_to_show):
        for h in range(H):
            ax = axes[r, h]
            w = attn[li][0, h].numpy()
            ax.imshow(w, cmap=SEQ, vmin=0, vmax=1)
            ax.set_title(f"layer {li} · head {h}", fontsize=10)
            ax.set_xticks(range(T))
            ax.set_yticks(range(T))
            if r == len(layers_to_show) - 1:
                ax.set_xticklabels(labs, rotation=90, fontsize=6.3, family="DejaVu Sans Mono")
            else:
                ax.set_xticklabels([])
            if h == 0:
                ax.set_yticklabels(labs, fontsize=6.3, family="DejaVu Sans Mono")
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Real attention weights from the trained checkpoint (row = query token, column = key token, "
                 "each row sums to 1)", x=0.01, ha="left", fontsize=12.5, fontweight="semibold", color=INK)
    fig.tight_layout()
    save(fig, "06_attention_heads.png")


def fig_layernorm_and_gelu():
    ids = torch.tensor([tok.encode(SENT, add_special_tokens=False)])
    _, _, _, ffn_pre, norm_io = run_with_captures(ids)
    # --- LayerNorm before/after (layer 0, norm1) for one token
    x_in, x_out = norm_io[0]
    tok_i = 6
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    ax = axes[0]
    xi = x_in[0, tok_i].numpy()
    xo = x_out[0, tok_i].numpy()
    bins = np.linspace(min(xi.min(), xo.min()), max(xi.max(), xo.max()), 50)
    ax.hist(xi, bins=bins, color=ORANGE, alpha=0.75, label=f"input  mean={xi.mean():+.2f} std={xi.std():.2f}",
            edgecolor="white", linewidth=0.6)
    ax.hist(xo, bins=bins, color=BLUE, alpha=0.75, label=f"output mean={xo.mean():+.2f} std={xo.std():.2f}",
            edgecolor="white", linewidth=0.6)
    ax.set_xlabel(f"value of each of the {cfg.d_model} features")
    ax.set_ylabel("count")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y")
    lbl = pieces([ids[0, tok_i].item()])[0]
    ax.set_title(f"layers[0].norm1 on token '{lbl}': one vector, before vs after LayerNorm", fontsize=11)
    # --- GELU curve + where real pre-activations live
    ax = axes[1]
    pre = ffn_pre[0][0].flatten().numpy()
    xs = np.linspace(-4, 4, 400)
    ax.hist(np.clip(pre, -4, 4), bins=80, density=True, color="#d6e7fa", edgecolor="white", linewidth=0.4,
            label="real linear1 outputs (layer 0)")
    gelu = 0.5 * xs * (1 + np.tanh(np.sqrt(2 / np.pi) * (xs + 0.044715 * xs ** 3)))
    ax.plot(xs, np.maximum(xs, 0) / 4, color=INK2, lw=1.4, ls="--", label="ReLU (scaled ÷4)")
    ax.plot(xs, gelu / 4, color=ORANGE, lw=2.2, label="GELU (scaled ÷4)")
    ax.set_xlabel("pre-activation value")
    ax.set_ylabel("density")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y")
    ax.set_title("FFN hidden layer: GELU is applied to these 1024-wide vectors", fontsize=11)
    fig.tight_layout()
    save(fig, "06_layernorm_gelu.png")


def fig_residual():
    ids = torch.tensor([tok.encode(SENT, add_special_tokens=False)])
    with torch.no_grad():
        emb = model.token_embedding(ids)
    _, hidden, _, _, _ = run_with_captures(ids)
    # hidden[i] = input of layer i (hidden[0] = embedding + positional encoding)
    with torch.no_grad():
        x = hidden[-1]
        x = model.layers[-1](x, self_attn_mask=create_causal_mask(ids.shape[1], ids.device))
    stages = [("token_embedding", emb)] + [(f"after pos_enc" if i == 0 else f"after layer {i-1}", h)
                                          for i, h in enumerate(hidden)] + [(f"after layer {cfg.num_layers-1}", x)]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    names = [s[0] for s in stages]
    norms = np.stack([s[1][0].norm(dim=-1).numpy() for s in stages])  # (stages, T)
    med = np.median(norms, axis=1)
    lo, hi = norms.min(axis=1), norms.max(axis=1)
    xs = np.arange(len(stages))
    ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0, label="min–max over the tokens")
    ax.plot(xs, med, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=2, label="median over the tokens")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("‖x‖ (L2 norm of one token's vector)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"The residual stream: size of each token's {cfg.d_model}-d vector as it travels through the model")
    subtitle(ax, f"This checkpoint is post-norm, so every layer ends with a LayerNorm (norm3) → the size is "
                 f"re-standardised to ≈√{cfg.d_model}≈{math.sqrt(cfg.d_model):.0f} after each layer.")
    save(fig, "05_residual_stream.png")


# ----------------------------------------------------------------------------
# 6. Embeddings: which words does the model think are similar?
# ----------------------------------------------------------------------------
def fig_embedding_similarity():
    words = ["cat", "dog", "bird", "girl", "boy", "mom", "happy", "sad", "big", "little", "ran", "played"]
    E = model.token_embedding.weight.detach()
    raw, ctx, kept = [], [], []
    for w in words:
        wid = tok.encode(" " + w, add_special_tokens=False)
        if len(wid) != 1:
            continue
        kept.append(w)
        raw.append(E[wid[0]])
        # same word, but read AFTER all decoder layers, at the end of a short story prefix
        ids = torch.tensor([tok.encode("Once upon a time there was a " + w, add_special_tokens=False)])
        with torch.no_grad():
            _, hidden = model(ids, return_hidden_states=True)
            x = model.layers[-1](hidden[-1], self_attn_mask=create_causal_mask(ids.shape[1], ids.device))
        ctx.append(x[0, -1])
    R = F.normalize(torch.stack(raw), dim=-1)
    C = torch.stack(ctx)
    C = F.normalize(C - C.mean(0), dim=-1)  # remove the shared direction, then compare
    n = len(kept)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, M, title in [
        (axes[0], R, "A) raw rows of token_embedding.weight"),
        (axes[1], C, "B) the same words after all decoder layers\n(last position of 'Once upon a time there was a ___', mean removed)"),
    ]:
        S = (M @ M.T).numpy()
        im = ax.imshow(S, cmap=DIV, vmin=-1, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(S[i, j]) > 0.6 else INK)
        ax.set_xticks(range(n))
        ax.set_xticklabels(kept, rotation=45, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(kept)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=10.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    fig.suptitle("Cosine similarity between word vectors (1 = same direction, 0 = unrelated, −1 = opposite)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="semibold", color=INK)
    save(fig, "05_embedding_similarity.png")


# ----------------------------------------------------------------------------
# 7. Parameter breakdown (real model + the 'small' config shape)
# ----------------------------------------------------------------------------
def count_parts(m: TransformerLanguageModel):
    parts = {"token_embedding (tied with lm_head)": m.token_embedding.weight.numel(),
             "attention q/k/v/out": 0, "FFN linear1 + linear2": 0, "LayerNorms": 0}
    for layer in m.layers:
        parts["attention q/k/v/out"] += sum(p.numel() for p in layer.self_attention.parameters())
        parts["FFN linear1 + linear2"] += sum(p.numel() for p in layer.ffn.parameters())
        parts["LayerNorms"] += sum(p.numel() for p in layer.norm1.parameters()) + \
            sum(p.numel() for p in layer.norm3.parameters())
    parts["LayerNorms"] += sum(p.numel() for p in m.final_norm.parameters())
    assert sum(parts.values()) == m.get_num_params()
    return parts


def fig_params():
    small_cfg = ModelConfig.load(str(ROOT / "submission" / "model_config.json"))
    small = TransformerLanguageModel(small_cfg)
    models = [(f"tiny (checkpoint in repo)\nd=256, L=4, H=4", count_parts(model)),
              (f"small (configs/small.yaml)\nd=384, L=6, H=6", count_parts(small))]
    keys = list(models[0][1].keys())
    fig, ax = plt.subplots(figsize=(12, 2.9))
    ax.set_axisbelow(True)
    for r, (name, parts) in enumerate(models):
        left = 0
        for k_i, k in enumerate(keys):
            v = parts[k] / 1e6
            ax.barh(r, v, left=left, color=SERIES[k_i], height=0.55, edgecolor="white", linewidth=2,
                    label=(k if k != "LayerNorms" else
                           f"LayerNorms ({models[0][1][k]:,} / {models[1][1][k]:,} params, too thin to see)")
                    if r == 0 else None)
            if v > 0.6:
                ax.text(left + v / 2, r, f"{v:.2f}M", ha="center", va="center", fontsize=8.5, color="white")
            left += v
        ax.text(left + 0.15, r, f"{left:.2f}M total", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[0] for m in models], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("parameters (millions)")
    ax.set_xlim(0, 16.5)
    ax.grid(axis="x")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=9)
    ax.set_title("Where the parameters live (counted from the real nn.Modules)")
    save(fig, "05_param_breakdown.png")


# ----------------------------------------------------------------------------
# 8. LR schedule (the real WarmupCosineScheduler driving a real AdamW)
# ----------------------------------------------------------------------------
def fig_lr():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    runs = [("tiny.yaml: warmup 200, 3 epochs ≈ 9,051 steps", 200, 3017 * 3, BLUE),
            ("small.yaml: warmup 500, 1 epoch ≈ 4,023 steps", 500, 4023, ORANGE)]
    for label, warm, total, c in runs:
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=3e-4)
        sch = create_scheduler(opt, "warmup_cosine", warmup_steps=warm, total_steps=total, min_lr=0.0)
        lrs = [opt.param_groups[0]["lr"]]  # lr used by the very first optimizer.step()
        for _ in range(total):
            sch.step()
            lrs.append(opt.param_groups[0]["lr"])
        ax.plot(np.arange(len(lrs)), np.array(lrs) * 1e4, color=c, lw=2, label=label)
    ax.set_xlabel("global_step (one scheduler.step() per optimizer step)")
    ax.set_ylabel("learning rate (×1e-4)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("WarmupCosineScheduler: linear warm-up, then half a cosine down to min_lr")
    subtitle(ax, "Computed by the real create_scheduler() + AdamW. Note: step 0 runs at the full base lr, "
                 "because the optimizer is created with lr=3e-4 and the scheduler only edits it after step 1.")
    save(fig, "07_lr_schedule.png")


# ----------------------------------------------------------------------------
# 9. Gradient accumulation timeline (pure illustration of the code path)
# ----------------------------------------------------------------------------
def fig_accum():
    fig, ax = plt.subplots(figsize=(13.5, 3.6))
    ax.axis("off")
    accum = 4
    n = 10
    ax.set_xlim(-0.2, n + 0.2)
    ax.set_ylim(-1.75, 2.35)
    for b in range(n):
        step = ((b + 1) % accum == 0) or (b + 1 == n)
        ax.add_patch(FancyBboxPatch((b + 0.06, 0.45), 0.88, 1.35, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="#e8f1fc", ec=BLUE, lw=1.2))
        ax.text(b + 0.5, 1.12, f"batch {b}\nforward\nloss / {accum}\nbackward", ha="center", va="center",
                fontsize=8, color=INK, linespacing=1.35)
        if step:
            ax.add_patch(FancyBboxPatch((b + 0.02, -1.55), 0.96, 1.4, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="#fdebe0", ec=ORANGE, lw=1.4))
            ax.text(b + 0.5, -0.85, "clip_grad_norm_\noptimizer.step\nzero_grad\nscheduler.step", ha="center",
                    va="center", fontsize=7.6, color=INK, linespacing=1.35)
            ax.annotate("", xy=(b + 0.5, -0.12), xytext=(b + 0.5, 0.43),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.3))
    ax.text(-0.1, 2.15, f"gradient_accumulation_steps = {accum}: gradients from {accum} batches add up "
                        "in .grad before one weight update (the last, partial group also steps).",
            fontsize=9.5, color=INK2)
    ax.set_title("Trainer.train_epoch(): when does the optimizer actually step?")
    save(fig, "07_grad_accumulation.png")


# ----------------------------------------------------------------------------
# 10. Next-token distribution, temperature, top-k, top-p
# ----------------------------------------------------------------------------
def fig_next_token():
    prompt = "Once upon a time, there was a little"
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)])
    with torch.no_grad():
        logits, _ = model(ids)
    last = logits[0, -1]
    probs = F.softmax(last, dim=-1)
    top = torch.topk(probs, 12)
    labs = [pieces([i])[0] for i in top.indices.tolist()]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    vals = top.values.numpy()
    cum = np.cumsum(vals)
    colors = [BLUE if c - v < 0.9 else "#c9c9c9" for c, v in zip(cum, vals)]
    ax.bar(range(12), vals, color=colors, width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(12))
    ax.set_xticklabels(labs, rotation=40, ha="right", family="DejaVu Sans Mono", fontsize=9)
    ax.set_ylabel("P(next token)")
    ax.axvline(4.5, color=ORANGE, lw=1.5, ls="--")
    ax.text(4.6, vals.max() * 0.92, "top_k = 5 keeps\neverything left of here", fontsize=8.5, color=INK2)
    ax.grid(axis="y")
    ax.set_title(f"logits[:, -1, :] → softmax, after the prompt\n“{prompt}”", fontsize=11)
    subtitle(ax, "Blue bars = the tokens top_p = 0.9 would keep (smallest set whose mass reaches 0.9).")
    ax = axes[1]
    k = 40
    for c, T in zip([GREEN, BLUE, ORANGE], [0.7, 1.0, 1.5]):
        p = F.softmax(last / T, dim=-1)
        ps = torch.sort(p, descending=True).values[:k].numpy()
        ax.plot(np.arange(1, k + 1), ps, color=c, lw=2, marker="o", ms=4, label=f"temperature {T}")
    ax.set_yscale("log")
    ax.set_xlabel("rank of the token (1 = most likely)")
    ax.set_ylabel("probability (log scale)")
    ax.grid(axis="y")
    ax.legend(fontsize=9)
    ax.set_title("logits / temperature: low T sharpens, high T flattens", fontsize=11)
    fig.tight_layout()
    save(fig, "08_next_token.png")


# ----------------------------------------------------------------------------
# 11. Cost of generation without a KV cache (measured on this machine)
# ----------------------------------------------------------------------------
def fig_gen_cost():
    lengths = list(range(8, 513, 24))
    times = []
    with torch.no_grad():
        for T in lengths:
            ids = torch.randint(4, cfg.vocab_size, (1, T))
            model(ids)
            t0 = time.perf_counter()
            for _ in range(3):
                model(ids)
            times.append((time.perf_counter() - t0) / 3 * 1000)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(lengths, times, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.5)
    ax.set_xlabel("current sequence length (prompt + tokens generated so far)")
    ax.set_ylabel("ms for ONE new token (CPU)")
    ax.grid(axis="y")
    ax.set_title("model.generate(): each new token re-runs the full sequence", fontsize=11)
    subtitle(ax, "Measured here on CPU with the repo checkpoint. Longer context → slower every step.")
    ax = axes[1]
    n = np.arange(1, 257)
    prompt = 8
    ax.plot(n, np.cumsum(prompt + n), color=ORANGE, lw=2, label="no KV cache (this repo): Σ (prompt + i)")
    ax.plot(n, prompt + n, color=GREEN, lw=2, label="with KV cache: prompt once, then 1 per step")
    ax.set_xlabel("tokens generated")
    ax.set_ylabel("token positions pushed through the model")
    ax.grid(axis="y")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Work grows quadratically without a cache", fontsize=11)
    fig.tight_layout()
    save(fig, "08_generation_cost.png")


if __name__ == "__main__":
    for fn in [fig_tokenization, fig_batch, fig_packed, fig_positional, fig_masks, fig_attention,
               fig_layernorm_and_gelu, fig_residual, fig_embedding_similarity, fig_params, fig_lr,
               fig_accum, fig_next_token, fig_gen_cost]:
        print(fn.__name__)
        fn()
    print("done")
