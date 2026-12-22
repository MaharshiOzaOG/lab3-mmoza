"""Independent helpers: my own prompt builder, counter, greedy decoder and answer parser.
Only the model class and tokenizer come from the project (they ARE the thing being tested)."""
import json, re, sys, time
import torch

PROJ = "/home/user/audit/proj"
sys.path.insert(0, PROJ)
from src.model.config import ModelConfig            # noqa: E402
from src.model.language_model import TransformerLanguageModel  # noqa: E402
from src.tokenizer.loading import load_tokenizer     # noqa: E402

torch.set_num_threads(4)
TOK = load_tokenizer(f"{PROJ}/assets/tokenizers/english_bytebpe_8k.json")
BOS, EOS = TOK.bos_token_id, TOK.eos_token_id
Q = re.compile(r'\nQuestion: How many times does the word "([^"]+)" appear\?\n$')
ANS = re.compile(r"</think>\s*Answer:\s*(-?\d+)")


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TransformerLanguageModel(ModelConfig.from_dict(ck["config"]["model_config"]))
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def parse(prompt):
    m = Q.search(prompt)
    lines = [l.split(". ", 1)[1] for l in prompt[: m.start()].split("\n")]
    return lines, m.group(1)


def count(word, line):
    return sum(1 for t in re.findall(r"[a-z]+", line.lower()) if t == word.lower())


def make(lines, word):
    story = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(lines))
    prompt = f'{story}\nQuestion: How many times does the word "{word}" appear?\n'
    per = [count(word, l) for l in lines]
    tot, steps = 0, []
    for i, c in enumerate(per):
        tot += c
        steps.append(f"line {i + 1} has {c}, total {tot}.")
    return {"prompt": prompt, "completion": "<think> " + " ".join(steps) + f" </think> Answer: {tot}", "answer": tot,
            "per_line": per}


def ids_of(prompt):
    return [BOS] + TOK.encode(prompt, add_special_tokens=False)


def answer_of(text):
    m = ANS.search(text)
    return int(m.group(1)) if m else None


def steps_of(text):
    return [int(x) for x in re.findall(r"line \d+ has (\d+)", text)]


@torch.no_grad()
def greedy_nocache(model, prefix_ids, max_new=170):
    """Plain loop: run the WHOLE sequence each step, take argmax of the last position. No cache, no batching."""
    seq = list(prefix_ids)
    out = []
    for _ in range(max_new):
        logits = model(torch.tensor([seq]))[0]
        t = int(logits[0, -1].argmax())
        if t == EOS:
            break
        seq.append(t)
        out.append(t)
    return TOK.decode(out)


@torch.no_grad()
def greedy_batch(model, prefixes, max_new=170, batch=64):
    """Greedy with the model's KV cache, same-length prefixes batched together (no padding). Returns texts."""
    texts = [None] * len(prefixes)
    groups = {}
    for i, p in enumerate(prefixes):
        groups.setdefault(len(p), []).append(i)
    for L, idx in groups.items():
        for b in range(0, len(idx), batch):
            chunk = idx[b:b + batch]
            x = torch.tensor([prefixes[i] for i in chunk])
            logits, _, past = model(x, use_cache=True)
            gen = []
            done = torch.zeros(len(chunk), dtype=torch.bool)
            for _ in range(max_new):
                t = logits[:, -1].argmax(-1, keepdim=True)
                gen.append(t)
                done |= t[:, 0] == EOS
                if done.all():
                    break
                logits, _, past = model(t, past_kvs=past, use_cache=True)
            g = torch.cat(gen, 1).tolist()
            for i, row in zip(chunk, g):
                if EOS in row:
                    row = row[: row.index(EOS)]
                texts[i] = TOK.decode(row)
    return texts
