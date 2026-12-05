"""
COE749 final project - Step 1b: latency of every unit (block, attention, MLP) in TinyLlama-1.1B.

For each unit, the script really SKIPS its computation (it does not just zero weights),
then measures:
  - prefill time  (processing the whole prompt once)
  - decode time   (average time per generated token, using the KV cache)
at two prompt lengths (default 128 and 1024 tokens), on the chosen device.

Delta-t for a unit = baseline time - time with that unit skipped.

Usage
  Colab (GPU):   !python time_units.py --device cuda --out timing_gpu.csv
  Laptop (CPU):  python time_units.py --device cpu  --out timing_cpu.csv
  Quick test:    python time_units.py --device cpu --quick
"""
import argparse, json, platform, statistics, time

import torch
import torch.nn as nn
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

p = argparse.ArgumentParser()
p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--prompt_lens", default="128,1024")
p.add_argument("--new_tokens", type=int, default=64, help="tokens generated per decode measurement")
p.add_argument("--repeats", type=int, default=7)
p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
p.add_argument("--out", default=None)
p.add_argument("--layers", default="", help="comma-separated layers to time (default: all)")
p.add_argument("--baseline_every", type=int, default=11, help="re-measure the baseline after this many units")
p.add_argument("--quick", action="store_true", help="only a few units, 1 repeat, to test the setup")
args = p.parse_args()

DEV = args.device
DTYPE = torch.float16 if DEV == "cuda" else torch.float32
if args.threads > 0:
    torch.set_num_threads(args.threads)
torch.manual_seed(0)

print(f"Loading {args.model} on {DEV} ({DTYPE}) ...")
tok = AutoTokenizer.from_pretrained(args.model)
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPE)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
model = model.to(DEV).eval()
layers = model.model.layers
N = len(layers)
orig_attn = [l.self_attn for l in layers]
orig_mlp = [l.mlp for l in layers]


class SkipAttention(nn.Module):
    """Stands in for a removed attention sub-layer: adds nothing to the residual stream."""
    n_out = 2  # recent transformers: (output, weights); older: (output, weights, cache)

    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, hidden_states, *a, **k):
        out = torch.zeros_like(hidden_states)
        return (out, None) if SkipAttention.n_out == 2 else (out, None, None)


class SkipMLP(nn.Module):
    """Stands in for a removed MLP sub-layer."""
    def forward(self, x):
        return torch.zeros_like(x)


def configure(skip_attn=(), skip_mlp=()):
    """Skip the given attention / MLP sub-layers; re-number the remaining attention
    layers so the KV cache only holds layers that still exist."""
    k = 0
    for i, l in enumerate(layers):
        if i in skip_attn:
            l.self_attn = SkipAttention(i)
        else:
            l.self_attn = orig_attn[i]
            l.self_attn.layer_idx = k
            k += 1
        l.mlp = SkipMLP() if i in skip_mlp else orig_mlp[i]


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def make_prompt(n):
    text = ("The history of science is the study of the development of science and scientific "
            "knowledge, including both the natural and social sciences. ") * 200
    ids = tok(text, return_tensors="pt").input_ids[:, :n]
    assert ids.shape[1] == n
    return ids.to(DEV)


@torch.no_grad()
def time_once(ids, new_tokens):
    sync(); t0 = time.perf_counter()
    out = model(ids, use_cache=True)
    sync(); t1 = time.perf_counter()
    past = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    for _ in range(new_tokens):
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
    sync(); t2 = time.perf_counter()
    return (t1 - t0) * 1000, (t2 - t1) * 1000 / new_tokens


def measure(ids, repeats):
    time_once(ids, 4)  # warm-up
    pre, dec = [], []
    for _ in range(repeats):
        a, b = time_once(ids, args.new_tokens)
        pre.append(a); dec.append(b)
    # min = least-disturbed run (noise only ever adds time); median kept for reference
    return min(pre), min(dec), statistics.median(pre), statistics.median(dec)


# ---- correctness check: skipping a module must equal zeroing its output projection ----
@torch.no_grad()
def check_skip_is_correct():
    ids = make_prompt(32)
    configure()
    for attempt in range(2):
        try:
            configure(skip_attn={5})
            a = model(ids).logits.float()
            break
        except ValueError:
            SkipAttention.n_out = 3  # older transformers versions
    configure()
    w = layers[5].self_attn.o_proj.weight
    saved = w.detach().clone(); w.zero_()
    b = model(ids).logits.float()
    w.copy_(saved)
    diff = (a - b).abs().max().item()
    print(f"Skip check (attention 5): max logit difference = {diff:.4g}")
    assert diff < 5e-2, "Skipping attention does not match zeroing it - stop and send this message."
    configure()


check_skip_is_correct()

units = [("baseline", -1)]
idx = [3, 4, 11] if args.quick else range(N)
if args.layers:
    idx = [int(x) for x in args.layers.split(",")]
units += [("block", i) for i in idx] + [("attn", i) for i in idx] + [("mlp", i) for i in idx]
repeats = 1 if args.quick else args.repeats

rows = []
for L in [int(x) for x in args.prompt_lens.split(",")]:
    ids = make_prompt(L)
    seq = []
    for j, u in enumerate(units):
        seq.append(u)
        if j > 0 and j % args.baseline_every == 0:
            seq.append(("baseline", -1))   # re-measure the baseline regularly to track drift
    seq.append(("baseline", -1))
    for kind, i in seq:
        sa = {i} if kind in ("attn", "block") else set()
        sm = {i} if kind in ("mlp", "block") else set()
        configure(sa, sm)
        pre, dec, pre_med, dec_med = measure(ids, repeats)
        rows.append({"device": DEV, "prompt_len": L, "type": kind, "layer": i,
                     "prefill_ms": round(pre, 3), "decode_ms_per_token": round(dec, 3),
                     "prefill_ms_median": round(pre_med, 3), "decode_ms_median": round(dec_med, 3)})
        print(f"[{DEV} L={L:5d}] {kind:>12} {i:>3}  prefill={pre:9.2f} ms  decode={dec:8.2f} ms/token")
    configure()

df = pd.DataFrame(rows)
# Each unit is compared with the baselines measured just before and just after it.
df["delta_prefill_ms"] = 0.0
df["delta_decode_ms"] = 0.0
for L in df.prompt_len.unique():
    idx = list(df.index[df.prompt_len == L])
    bpos = [k for k in idx if df.at[k, "type"] == "baseline"]
    for k in idx:
        before = [b for b in bpos if b <= k][-1]
        after = next((b for b in bpos if b >= k), before)
        for col, dcol in [("prefill_ms", "delta_prefill_ms"), ("decode_ms_per_token", "delta_decode_ms")]:
            ref = (df.at[before, col] + df.at[after, col]) / 2
            df.at[k, dcol] = ref - df.at[k, col]
    b = df.loc[bpos, "decode_ms_per_token"]
    print(f"L={L}: baseline decode across the run: min {b.min():.2f}, max {b.max():.2f} ms/token "
          f"(spread {b.max() - b.min():.2f}; smaller = more stable)")

out = args.out or f"timing_{DEV}{'_quick' if args.quick else ''}.csv"
df.to_csv(out, index=False)
info = {"device": DEV, "dtype": str(DTYPE), "torch": torch.__version__,
        "transformers": transformers.__version__, "threads": torch.get_num_threads(),
        "cpu": platform.processor(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
        "new_tokens": args.new_tokens, "repeats": repeats}
json.dump(info, open(out.replace(".csv", "_info.json"), "w"), indent=1)
print(f"\nSaved {out} and {out.replace('.csv', '_info.json')}")
print(json.dumps(info, indent=1))
