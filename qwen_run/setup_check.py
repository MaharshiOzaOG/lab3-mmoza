"""SETUP step 3+4: download Qwen3-1.7B if missing, then check the GPU and the libraries."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "Qwen3-1.7B"                    # full weights (3.8 GB, public, from Qwen)
MODEL4 = HERE / "models" / "Qwen3-1.7B-4bit-mine"         # my saved 4-bit copy (1.3 GB, private, my HF account)
NEEDED = ["config.json", "tokenizer.json", "model.safetensors.index.json",
          "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
NEEDED4 = ["config.json", "tokenizer.json", "model_4bit_mine.safetensors"]
MY_REPO = "messiozark/qwen3-1.7b-4bit-mmoza"

have_full = all((MODEL / n).exists() for n in NEEDED)
have_4bit = all((MODEL4 / n).exists() for n in NEEDED4)
if have_full or have_4bit:
    print(f"== Weights already here: {'full ' if have_full else ''}{'4-bit' if have_4bit else ''}, no download needed")
else:
    from huggingface_hub import snapshot_download
    try:
        print(f"== Downloading my 4-bit copy (~1.3 GB) from {MY_REPO} (private: needs 'hf auth login' once)")
        snapshot_download(MY_REPO, allow_patterns=["models/Qwen3-1.7B-4bit-mine/*"], local_dir=str(HERE))
        assert all((MODEL4 / n).exists() for n in NEEDED4)
    except Exception as e:
        print(f"   could not get it ({type(e).__name__}). Downloading the full Qwen3-1.7B (~3.8 GB) from Qwen instead")
        snapshot_download("Qwen/Qwen3-1.7B", local_dir=str(MODEL))

print("== Checking libraries and GPU")
import torch, transformers, bitsandbytes  # noqa: E401,F401
print(f"torch {torch.__version__}, transformers {transformers.__version__}, bitsandbytes {bitsandbytes.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("FAILED: no CUDA GPU found. The 4-bit model needs an NVIDIA card.")
print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
import sys
sys.path.insert(0, str(HERE))
from src.qwen import QwenTokenizer  # noqa: E402
ids = QwenTokenizer().encode("Hello")
print(f"Qwen tokenizer OK ({len(ids)} tokens for 'Hello')")
print("SETUP OK")
