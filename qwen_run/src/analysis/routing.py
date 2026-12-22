"""
MoE routing logs (MOE STEP 1, 2026-12-22).

Every token gets 3 labels. They are only used for the logs; the model never sees them.
    task:  story, count, where, who, wordmath, multiply, mix
    type:  digit, word, punct, space, step (row, col, w, c, total ...), marker (<think> </think> Answer:), special (BOS EOS)
    part:  story, question, think, answer

RoutingRecorder turns on routing recording in every MoE layer, and after each forward pass
adds "which expert was picked" into one count table per layer:
    counts[layer, task, type, part, expert]  = how many picks
    weight_sum[same]                         = sum of the router weights of those picks
    prob_sum[layer, task, expert]            = sum of the full router probabilities (all experts, not just picked)
    tokens[task, type, part]                 = how many tokens had this label
All of it stays on the GPU (bincount), so it is cheap. write_csv() saves it.
"""

import csv
import json
import os

import torch

TASKS = ["story", "count", "where", "who", "wordmath", "multiply", "mix"]
TYPES = ["digit", "word", "punct", "space", "step", "marker", "special"]
PARTS = ["story", "question", "think", "answer"]

STEP_WORDS = {"row", "col", "add", "w", "c", "x", "total", "line", "has", "then", "order"}


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def build_type_table(tokenizer) -> torch.Tensor:
    """One type id for every token id in the vocabulary, decided from the token's text."""
    special_ids = {tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id}
    table = torch.zeros(tokenizer.vocab_size, dtype=torch.long)
    for token_id in range(tokenizer.vocab_size):
        if token_id in special_ids:
            table[token_id] = TYPES.index("special")
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=False).strip()
        if text == "":
            kind = "space"
        elif text.isdigit():
            kind = "digit"
        elif text.lower() in STEP_WORDS:
            kind = "step"
        elif not any(ch.isalnum() for ch in text):
            kind = "punct"
        else:
            kind = "word"
        table[token_id] = TYPES.index(kind)
    return table


def encode_labeled(tokenizer, type_table, task, prompt="", completion=None, story_text=None):
    """Encode one example piece by piece, so every token's part is known for sure.

    Returns ids, type_ids, part_ids (3 lists of the same length). The ids ARE the model input:
    encoding piece by piece is what the SFT data does too (prompt and completion apart).
      story_text: a plain story (task "story"), all tokens part "story".
      prompt:     text before "Question:" is part "story", from "Question:" on is part "question".
      completion: "<think> ... </think> Answer: N": markers are type "marker",
                  the steps are part "think", the answer is part "answer".
    """
    pieces = []  # (text, part, is_marker)
    if story_text is not None:
        pieces.append((story_text, "story", False))
    else:
        cut = prompt.find("Question:")
        if cut > 0:
            pieces.append((prompt[:cut], "story", False))
            pieces.append((prompt[cut:], "question", False))
        else:
            pieces.append((prompt, "question", False))
        if completion is not None:
            start, end = completion.find("<think>"), completion.find("</think>")
            if start == 0 and end > 0:
                after = completion[end + len("</think>"):]
                answer_at = after.find("Answer:")
                pieces.append(("<think>", "think", True))
                pieces.append((completion[len("<think>"):end], "think", False))
                pieces.append(("</think>", "think", True))
                if answer_at >= 0:
                    pieces.append((after[:answer_at] + "Answer:", "answer", True))
                    pieces.append((after[answer_at + len("Answer:"):], "answer", False))
                else:
                    pieces.append((after, "answer", False))
            else:
                pieces.append((completion, "answer", False))

    ids = [tokenizer.bos_token_id]
    types = [TYPES.index("special")]
    parts = [PARTS.index(pieces[0][1])]
    for text, part, is_marker in pieces:
        if text == "":
            continue
        piece_ids = tokenizer.encode(text, add_special_tokens=False)
        ids += piece_ids
        types += [TYPES.index("marker") if is_marker else int(type_table[i]) for i in piece_ids]
        parts += [PARTS.index(part)] * len(piece_ids)
    if completion is not None or story_text is not None:
        ids.append(tokenizer.eos_token_id)
        types.append(TYPES.index("special"))
        parts.append(parts[-1])
    return ids, types, parts


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------
def moe_layers(model):
    """[(layer number, MoE module)] for every decoder layer whose FFN records routing."""
    model = model.module if hasattr(model, "module") else model
    return [(i, layer.ffn) for i, layer in enumerate(model.layers) if hasattr(layer.ffn, "record_routing")]


class RoutingRecorder:
    def __init__(self, model):
        self.layers = moe_layers(model)
        assert self.layers, "this model has no MoE layers"
        first = self.layers[0][1]
        self.num_experts = first.num_experts
        self.top_k = first.top_k
        device = first.gate.weight.device
        L, T, Y, P, E = len(self.layers), len(TASKS), len(TYPES), len(PARTS), self.num_experts
        self.shape = (L, T, Y, P, E)
        self.counts = torch.zeros(self.shape, device=device)
        self.weight_sum = torch.zeros(self.shape, device=device)
        self.prob_sum = torch.zeros((L, T, E), device=device)
        self.tokens = torch.zeros((T, Y, P), device=device)

    def on(self):
        for _, ffn in self.layers:
            ffn.record_routing = True

    def off(self):
        for _, ffn in self.layers:
            ffn.record_routing = False
            ffn.last_routing = None

    def reset(self):
        for t in (self.counts, self.weight_sum, self.prob_sum, self.tokens):
            t.zero_()

    @torch.no_grad()
    def collect(self, task_ids, type_ids, part_ids, valid):
        """Call right after model(input_ids). All 4 arguments: (B, T) tensors on the model's device.
        valid = 1 for real tokens, 0 for padding (padding is not counted)."""
        L, T, Y, P, E = self.shape
        keep = valid.reshape(-1).bool()                                       # (N,)
        label = (task_ids.reshape(-1) * Y + type_ids.reshape(-1)) * P + part_ids.reshape(-1)  # one number per token
        label = label[keep]
        self.tokens += torch.bincount(label, minlength=T * Y * P).float().view(T, Y, P)
        task_kept = task_ids.reshape(-1)[keep]
        for l, (_, ffn) in enumerate(self.layers):
            r = ffn.last_routing
            idx = r["indices"][keep]                                          # (n, top_k)
            w = r["weights"][keep].float()                                    # (n, top_k)
            code = label.unsqueeze(-1) * E + idx                              # (n, top_k): label and expert in one number
            self.counts[l] += torch.bincount(code.reshape(-1), minlength=T * Y * P * E).float().view(T, Y, P, E)
            self.weight_sum[l] += torch.bincount(code.reshape(-1), weights=w.reshape(-1),
                                                 minlength=T * Y * P * E).view(T, Y, P, E)
            self.prob_sum[l].index_add_(0, task_kept, r["probs"][keep])       # (n, E) summed per task

    # ---------------- summaries ----------------
    def layer_summary(self):
        """Per layer x expert: picks, share, mean weight, mean router prob, entropy of the load, idle flag."""
        rows = []
        for l, (layer_no, _) in enumerate(self.layers):
            picks = self.counts[l].sum(dim=(0, 1, 2))                         # (E,)
            total = picks.sum().clamp(min=1)
            share = picks / total
            wsum = self.weight_sum[l].sum(dim=(0, 1, 2))
            n_tokens = self.tokens.sum().clamp(min=1)
            probs = self.prob_sum[l].sum(dim=0) / n_tokens
            entropy = -(share.clamp(min=1e-9) * share.clamp(min=1e-9).log()).sum().item()
            for e in range(self.num_experts):
                rows.append({
                    "layer": layer_no, "expert": e, "picks": int(picks[e]),
                    "share": round(share[e].item(), 5),
                    "mean_weight": round((wsum[e] / picks[e].clamp(min=1)).item(), 5),
                    "mean_prob": round(probs[e].item(), 5),
                    "load_entropy": round(entropy, 4),
                    "idle": int(share[e].item() < 0.02),
                })
        return rows

    def label_rows(self):
        """Per layer x expert x task x type x part (non-empty only): picks, share of this label's picks, lift."""
        rows = []
        L, T, Y, P, E = self.shape
        for l, (layer_no, _) in enumerate(self.layers):
            overall = self.counts[l].sum(dim=(0, 1, 2))
            overall = overall / overall.sum().clamp(min=1)                   # each expert's share of everything
            for t in range(T):
                for y in range(Y):
                    for p in range(P):
                        c = self.counts[l, t, y, p]
                        n = c.sum().item()
                        if n == 0:
                            continue
                        for e in range(E):
                            share = c[e].item() / n
                            lift = share / overall[e].item() if overall[e] > 0 else 0.0
                            rows.append({
                                "layer": layer_no, "expert": e, "task": TASKS[t], "token_type": TYPES[y],
                                "part": PARTS[p], "picks": int(c[e]), "share": round(share, 5),
                                "lift": round(lift, 4),
                                "mean_weight": round((self.weight_sum[l, t, y, p, e] / c[e].clamp(min=1)).item(), 5),
                            })
        return rows


def write_csv(path, rows, extra=None):
    """Append rows to a CSV (writes the header the first time). extra = columns added in front, e.g. {"step": 400}."""
    if not rows:
        return
    rows = [{**(extra or {}), **r} for r in rows]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def probe_snapshot(model, recorder, examples, device):
    """Run the fixed probe examples one by one and keep, for every token, the top-k experts and
    their weights in every MoE layer. Compact, so a snapshot is small:
        {"task", "ids", "types", "parts",
         "experts": [layer][token][k],  "weights": [layer][token][k] (2 decimals)}
    Save the returned list with json.dump(..., separators=(",", ":"))."""
    was_training = model.training
    model.eval()
    recorder.on()
    out = []
    for ex in examples:
        model(torch.tensor([ex["ids"]], device=device))
        experts, weights = [], []
        for _, ffn in recorder.layers:
            r = ffn.last_routing
            experts.append(r["indices"].tolist())
            weights.append([[round(v, 2) for v in row] for row in r["weights"].float().tolist()])
        out.append({"task": ex["task"], "ids": ex["ids"], "types": ex["types"], "parts": ex["parts"],
                    "experts": experts, "weights": weights})
    recorder.off()
    if was_training:
        model.train()
    return out


def load_probe(path, tokenizer, type_table, max_len=512):
    """Read the probe jsonl (made by scripts/moe/make_probe_set.py) and label every example."""
    examples = []
    for line in open(path, encoding="utf-8"):
        ex = json.loads(line)
        if ex["task"] == "story":
            ids, types, parts = encode_labeled(tokenizer, type_table, "story", story_text=ex["text"])
        else:
            ids, types, parts = encode_labeled(tokenizer, type_table, ex["task"], ex["prompt"], ex["completion"])
        examples.append({"task": ex["task"], "ids": ids[:max_len], "types": types[:max_len], "parts": parts[:max_len]})
    return examples
