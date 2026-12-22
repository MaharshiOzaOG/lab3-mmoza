#!/usr/bin/env python3
r"""CHAT PAGE: type a prompt, pick a model, see its answer. Runs only on this laptop (127.0.0.1).

start:  tools\chat_ui\START.cmd
stop:   close its window

It only READS checkpoints. The only thing it writes is its own chat log: tools\chat_ui\chats\<date>.jsonl
It uses the processor, not the graphics card, so it can run next to a training run (--device cuda to change that).
"""
import argparse
import io
import json
import pickle
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
import zipfile
from collections import OrderedDict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8766)  # QWEN copy: 8766, so it can run next to the old page (8765)
ap.add_argument("--device", default="cpu", help="cpu or cuda (cuda only when nothing is training)")
ap.add_argument("--threads", type=int, default=4, help="processor threads; low, so training keeps the rest")
ap.add_argument("--models", nargs="*", default=["checkpoints", "runs", "submission"], help="folders to look for .pt files in")
ap.add_argument("--chats", default=str(HERE / "chats"), help="folder for the chat log")
ap.add_argument("--open", action="store_true", help="open the page in the browser")
ap.add_argument("--preload", default="qwen/mine4bit", help="model to load at start and keep (\"\" = none)")  # QWEN
args = ap.parse_args()
URL = f"http://127.0.0.1:{args.port}"

if args.open:                                              # already running: just show the page
    try:
        with urllib.request.urlopen(URL + "/api/ping", timeout=1) as r:
            if json.load(r).get("app") == "chat_ui":
                print("Already running. Opening the page.")
                webbrowser.open(URL)
                sys.exit(0)
    except (OSError, ValueError):
        pass

print("Starting...", flush=True)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import modes  # noqa: E402
from src.analysis.routing import moe_layers  # noqa: E402
from src.model.config import ModelConfig  # noqa: E402
from src.model.language_model import TransformerLanguageModel  # noqa: E402
from src.tokenizer.loading import load_tokenizer  # noqa: E402
from src import qwen  # noqa: E402  QWEN

torch.set_num_threads(args.threads)
DEVICE = torch.device(args.device)
TOKENIZER = load_tokenizer(str(ROOT / "assets" / "tokenizers" / "english_bytebpe_8k.json"))
MODES = {m["id"]: m for m in modes.MODES}
QWEN_TOKENIZER = qwen.QwenTokenizer() if (qwen.DEFAULT_DIR / "tokenizer.json").exists() else None  # QWEN
BUSY = threading.Lock()                                    # one answer at a time


# --------------------------------------------------------------- the list of models
class _Skip:
    """Stands in for every object in a checkpoint we don't need (tensors, optimizer state)."""
    def __init__(self, *a, **k): pass
    def __setstate__(self, state): pass
    def __setitem__(self, k, v): pass
    def append(self, v): pass


class _Peek(pickle.Unpickler):
    """Reads the settings out of a checkpoint without loading its weights."""
    def find_class(self, module, name):
        return OrderedDict if (module, name) == ("collections", "OrderedDict") else _Skip

    def persistent_load(self, pid):
        return None


_peeked = {}                                               # (path, time, size) -> model kind


def model_kind(path):
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _peeked:
        kind = "?"
        try:
            with zipfile.ZipFile(path) as z:
                name = next(n for n in z.namelist() if n.endswith("data.pkl"))
                ck = _Peek(io.BytesIO(z.read(name))).load()
            cfg = ck["config"]["model_config"]
            kind = "MoE" if str(cfg.get("ffn_type", "")).startswith("moe") else "dense"
        except Exception:                                  # e.g. being written right now, or no settings inside
            if (path.parent / "model_config.json").exists():
                cfg = json.loads((path.parent / "model_config.json").read_text(encoding="utf-8"))
                kind = "MoE" if str(cfg.get("ffn_type", "")).startswith("moe") else "dense"
        _peeked[key] = kind
    return _peeked[key]


def run_label(folder):
    """The Verdict line of RUN_LABEL.txt, if there is one."""
    f = folder / "RUN_LABEL.txt"
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Verdict:"):
                return line[len("Verdict:"):].strip()
    return ""


def find_models():
    """{id: info} for every checkpoint, newest first."""
    found = {}
    for top in args.models:
        top = (ROOT / top).resolve()
        for path in top.rglob("*.pt"):
            if path.name.startswith("checkpoint_") and any(
                    (path.parent / n).exists() for n in ("best_model.pt", "final_model.pt")):
                continue                                   # a save for resuming; the folder has a proper model
            try:
                name = path.relative_to(ROOT).as_posix() if ROOT in path.parents else path.as_posix()
                found[name] = {"id": name, "path": path, "folder": name.rsplit("/", 1)[0], "file": path.name,
                               "kind": model_kind(path), "time": path.stat().st_mtime, "label": run_label(path.parent)}
            except OSError:
                continue
    found = dict(sorted(found.items(), key=lambda kv: -kv[1]["time"]))
    if (qwen.DEFAULT_DIR / "config.json").exists():       # QWEN: two ways to run the downloaded Qwen3-1.7B
        t = (qwen.DEFAULT_DIR / "config.json").stat().st_mtime
        for key, what in (("mine4bit", "MY code, 4-bit, graphics card (~1.4 GB)"), ("hf4bit", "Hugging Face 4-bit, graphics card"), ("mine", "MY code, full float32, CPU, slow")):
            found[f"qwen/{key}"] = {"id": f"qwen/{key}", "path": qwen.DEFAULT_DIR, "folder": "Qwen3-1.7B",
                                     "file": what, "kind": "Qwen", "time": t, "label": "", "qwen": key}
    return found


# --------------------------------------------------------------- loading and answering
_loaded = OrderedDict()                                    # (path, time) -> model; the last 2 stay in memory
STATUS = {"loading": None}                               # QWEN: what is being loaded right now (shown on the page)


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_status():
    """For the page: which models are in memory, and how much of the graphics card is used."""
    loaded = [("qwen/" + k[2]) if k[2] else Path(k[0]).relative_to(ROOT).as_posix() for k in _loaded]
    st = {"loaded": loaded, "loading": STATUS["loading"]}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        st.update(gpu_used_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                  card_used_gb=round((total - free) / 1e9, 2), card_total_gb=round(total / 1e9, 2))
    return st


def get_model(path, qwen_kind=None):
    key = (str(path), path.stat().st_mtime, qwen_kind)
    if key in _loaded:
        _loaded.move_to_end(key)
        return _loaded[key]
    if qwen_kind:                                         # QWEN: loaded ONCE, then stays on the graphics card for every prompt
        for k in [k for k in _loaded if k[2]]:            # only one Qwen at a time on the 4 GB card
            del _loaded[k]
        free_gpu()
        STATUS["loading"] = "qwen/" + qwen_kind
        try:
            model = {"mine": qwen.load_my_qwen, "mine4bit": qwen.load_qwen_4bit_any, "hf4bit": qwen.HFQwen4bit}[qwen_kind]()
        finally:
            STATUS["loading"] = None
        model.tokenizer = QWEN_TOKENIZER
        _loaded[key] = model
        return model
    ck = torch.load(path, map_location="cpu", weights_only=False)      # our own files only
    if isinstance(ck, dict) and "model_state_dict" in ck:
        weights = ck["model_state_dict"]
    else:
        weights = ck
    try:
        cfg = ck["config"]["model_config"]
    except (KeyError, TypeError):
        cfg = json.loads((path.parent / "model_config.json").read_text(encoding="utf-8"))
    model = TransformerLanguageModel(ModelConfig.from_dict(cfg))
    model.load_state_dict(weights)
    model.to(DEVICE).eval()
    model.tokenizer = TOKENIZER                           # QWEN: each model carries its tokenizer
    _loaded[key] = model
    small = [k for k in _loaded if not k[2]]              # QWEN: only my small models get pushed out, never the Qwen
    for k in small[:-1]:
        del _loaded[k]
    return model


def read_routing(layers, n):
    """After a forward pass over n tokens: for every token, for every MoE layer, [[expert, weight], ...]."""
    per_layer = []
    for _, ffn in layers:
        idx = ffn.last_routing["indices"].tolist()
        w = ffn.last_routing["weights"].tolist()
        per_layer.append([[[e, round(x, 3)] for e, x in zip(ii, ww)] for ii, ww in zip(idx, w)])
    return [[layer[t] for layer in per_layer] for t in range(n)]


def one_token(i, tok=None):
    return (tok or TOKENIZER).decode([i], skip_special_tokens=False)


@torch.no_grad()
def answer(model, prompt, max_new_tokens, temperature, first_line_only):
    """Yields events for the page: "prompt", then one "token" per new token, then "done".
    Same steps as model.generate(), written out here so every token can be shown at once, with its experts."""
    cfg = model.config
    tok = model.tokenizer                                 # QWEN: Qwen's tokenizer for Qwen, mine for my models
    is_qwen = tok is QWEN_TOKENIZER
    stop = tok.stop_ids if is_qwen else {cfg.eos_token_id}
    ids = ([] if tok.bos_token_id is None else [tok.bos_token_id]) + tok.encode(prompt, add_special_tokens=False)
    if len(ids) >= cfg.max_seq_len:
        raise ValueError(f"The prompt is {len(ids)} tokens. This model can hold {cfg.max_seq_len}. Make it shorter.")
    layers = moe_layers(model) if cfg.ffn_type.startswith("moe") else []
    for _, ffn in layers:
        ffn.record_routing = True
    try:
        logits, _, past = model(torch.tensor([ids], device=DEVICE), past_kvs=None, use_cache=True)
        event = {"type": "prompt", "prompt": prompt, "count": len(ids), "moe_layers": [i for i, _ in layers]}
        if layers:
            event["experts"] = layers[0][1].num_experts
            event["tokens"] = [{"s": one_token(i, tok), "r": r} for i, r in zip(ids, read_routing(layers, len(ids)))]
        yield event

        new, start, why = [], time.time(), "length"
        room = cfg.max_seq_len - len(ids)
        for _ in range(min(max_new_tokens, room)):
            probs = F.softmax(logits[0, -1].float(), dim=-1)
            if temperature > 0 and is_qwen:               # QWEN: top-k 20 + top-p 0.95, as Qwen suggests
                v, i = (logits[0, -1].float() / temperature).topk(20)
                q = F.softmax(v, dim=-1)
                q = q * ((q.cumsum(-1) - q) < 0.95)
                nxt = int(i[torch.multinomial(q / q.sum(), 1)])
            elif temperature > 0:
                nxt = int(torch.multinomial(F.softmax(logits[0, -1].float() / temperature, dim=-1), 1))
            else:
                nxt = int(probs.argmax())
            if nxt in stop:
                why = "end"
                break
            if first_line_only and new and "\n" in one_token(nxt, tok):
                why = "end"
                break
            new.append(nxt)
            top_p, top_i = probs.topk(5)
            event = {"type": "token", "s": one_token(nxt, tok), "text": tok.decode(new), "p": round(float(probs[nxt]), 4),
                     "top": [[one_token(i, tok), round(p, 4)] for i, p in zip(top_i.tolist(), top_p.tolist())]}
            # The new token goes through the model now: that gives its experts, and the scores for the next token.
            logits, _, past = model(torch.tensor([[nxt]], device=DEVICE), past_kvs=past, use_cache=True)
            if layers:
                event["r"] = read_routing(layers, 1)[0]
            yield event
        text = tok.decode(new)
        yield {"type": "done", "text": text, "why": why, "count": len(new), "seconds": round(time.time() - start, 2),
               "check": modes.check_answer(prompt, text)}
    finally:
        for _, ffn in layers:
            ffn.record_routing = False
            ffn.last_routing = None


# --------------------------------------------------------------- the web part
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def allowed(self):
        """Only this laptop's own page may talk to the server (not another website open in the browser)."""
        return self.headers.get("Host", "") in (f"127.0.0.1:{args.port}", f"localhost:{args.port}")

    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "not allowed"})
        if self.path == "/":
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html")
        if self.path == "/api/ping":
            return self.send(200, {"app": "chat_ui"})
        if self.path == "/api/status":                    # QWEN
            return self.send(200, gpu_status())
        if self.path == "/api/setup":
            models = [{k: v for k, v in m.items() if k != "path"} for m in find_models().values()]
            shown = [{k: v for k, v in m.items() if k != "build"} for m in modes.MODES]
            return self.send(200, {"models": models, "modes": shown, "device": args.device})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send(403, {"error": "not allowed"})
        if self.path in ("/api/unload", "/api/load"):    # QWEN: buttons on the page
            ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/unload":
                with BUSY:
                    _loaded.clear()
                    free_gpu()
                return self.send(200, gpu_status())
            info = find_models().get(ask.get("model", ""))
            if info is None:
                return self.send(404, {"error": "no such model"})
            threading.Thread(target=lambda: self._load(info), daemon=True).start()
            return self.send(200, gpu_status())
        if self.path != "/api/chat":
            return self.send(404, {"error": "not found"})
        ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with BUSY:
                self.chat(ask)
        except OSError:                                    # Stop was pressed, or the page was closed
            pass
        except Exception as e:
            if not isinstance(e, ValueError):
                traceback.print_exc()
            try:
                self.event({"type": "error", "error": str(e) or type(e).__name__})
            except OSError:
                pass

    @staticmethod
    def _load(info):
        with BUSY:
            try:
                get_model(info["path"], info.get("qwen"))
            except Exception:
                traceback.print_exc()

    def event(self, e):
        self.wfile.write((json.dumps(e) + "\n").encode())
        self.wfile.flush()

    def chat(self, ask):
        info = find_models().get(ask["model"])
        if info is None:
            raise ValueError("That model file is not there any more. Reload the page.")
        mode = MODES[ask["mode"]]
        for f in mode["fields"]:
            if f["required"] and not ask["typed"].get(f["id"], "").strip():
                raise ValueError(f"{f['label']} is empty.")
        self.event({"type": "loading"})
        try:
            model = get_model(info["path"], info.get("qwen"))
        except Exception as e:
            traceback.print_exc()
            raise ValueError(f"Could not load this model: {str(e)[:300]}") from e
        n = max(1, min(int(ask.get("max_new_tokens", 200)), qwen.MAX_LEN if info.get("qwen") else 500))  # QWEN: up to the 4096 cap
        temperature = max(0.0, min(float(ask.get("temperature", 0)), 2.0))
        prompt, notes = mode["build"](ask["typed"], {"root": ROOT, "tokenizer": model.tokenizer,
                                                      "max_seq_len": model.config.max_seq_len, "max_new_tokens": n})
        if notes:
            self.event({"type": "notes", "notes": notes})
        for e in answer(model, prompt, n, temperature, mode["first_line_only"]):
            self.event(e)
            if e["type"] == "done":
                self.save(ask, prompt, temperature, e)

    def save(self, ask, prompt, temperature, done):
        folder = Path(args.chats)
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        row = {"time": now.isoformat(timespec="seconds"), "model": ask["model"], "mode": ask["mode"],
               "temperature": temperature, "prompt": prompt, "answer": done["text"], "check": done["check"]}
        with open(folder / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                            # Windows: a second copy must fail, not share the port


if __name__ == "__main__":
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Port {args.port} is used by another program. Try: START.cmd --port {args.port + 1}")
    print(f"Chat page: {URL}   (on {args.device})\nClose this window to stop it.", flush=True)
    if args.preload and args.preload in find_models():   # QWEN: start loading straight away, it stays on the GPU
        print(f"Loading {args.preload} onto the graphics card (about 3 minutes)...", flush=True)
        threading.Thread(target=lambda: (Handler._load(find_models()[args.preload]),
                                         print("Loaded. Ready.", gpu_status(), flush=True)), daemon=True).start()
    if args.open:
        webbrowser.open(URL)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
