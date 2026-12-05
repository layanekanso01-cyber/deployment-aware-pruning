"""
COE749 final project - Step 4: REAL speed of the pruned models (full, Shortened LLaMA, ours).

Speed only depends on WHICH parts are removed (LoRA is merged into the same matrices),
so this script builds every pruned architecture from the base TinyLlama in place and times it.
The models are measured in interleaved rounds (full, SL, DA_..., full, SL, ...), and each model's
speedup is computed against the full model measured in the SAME round, which cancels slow drift
(heat, background tasks).

Usage
  Colab (GPU):   !python time_models.py --device cuda
  Laptop (CPU):  python time_models.py --device cpu --threads 4
  Quick test:    python time_models.py --device cpu --quick
"""
import argparse, json, platform, statistics, time

import torch
import torch.nn as nn
import pandas as pd
import transformers
from transformers import AutoModelForCausalLM

# Removed units chosen in Step 2 (BookCorpus scores). Copied from selections.json.
VARIANTS = {
    "full": [],
    "SL": [("block", 5), ("block", 9), ("block", 10), ("block", 12), ("block", 13)],
    "DA_gpu_decode": [("attn", 3), ("attn", 5), ("attn", 6), ("attn", 8), ("attn", 12), ("attn", 17)],
    "DA_cpu_decode": [("attn", 3), ("attn", 5), ("attn", 6), ("attn", 8), ("block", 10), ("mlp", 11),
                      ("attn", 12), ("block", 13), ("attn", 17)],
    "DA_gpu_prefill1024": [("attn", 3), ("attn", 5), ("attn", 6), ("attn", 8), ("mlp", 9), ("block", 10),
                           ("mlp", 11), ("attn", 12), ("block", 13), ("attn", 17)],
    "DA_cpu_prefill1024": [("mlp", 5), ("mlp", 9), ("mlp", 10), ("mlp", 11), ("mlp", 12), ("mlp", 13),
                           ("mlp", 14)],
}

p = argparse.ArgumentParser()
p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--prompt_lens", default="128,1024")
p.add_argument("--new_tokens", type=int, default=0, help="tokens per decode measurement (0 = 64 GPU / 32 CPU)")
p.add_argument("--rounds", type=int, default=0, help="interleaved rounds (0 = 10 GPU / 5 CPU)")
p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
p.add_argument("--variants", default="", help="comma-separated subset (default: all)")
p.add_argument("--variants_file", default="", help="JSON {name: [[type, layer], ...]} e.g. variants_all.json from step 2b")
p.add_argument("--out", default=None)
p.add_argument("--quick", action="store_true", help="1 round, short prompts, to test the setup")
args = p.parse_args()

DEV = args.device
GPU = DEV == "cuda"
DTYPE = torch.float16 if GPU else torch.float32
NEW = args.new_tokens or (64 if GPU else 32)
ROUNDS = 1 if args.quick else (args.rounds or (10 if GPU else 5))
LENS = [32] if args.quick else [int(x) for x in args.prompt_lens.split(",")]
if args.variants_file:
    VARIANTS = {k: [tuple(u) for u in v] for k, v in json.load(open(args.variants_file)).items()}
    VARIANTS.setdefault("full", [])
names = [v for v in (args.variants.split(",") if args.variants else VARIANTS)]
if "full" not in names:
    names = ["full"] + names
if args.threads > 0:
    torch.set_num_threads(args.threads)

print(f"Loading {args.model} on {DEV} ({DTYPE}) ...")
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPE)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
model = model.to(DEV).eval()
ORIG_LAYERS = list(model.model.layers)
ORIG_ATTN = [l.self_attn for l in ORIG_LAYERS]
ORIG_MLP = [l.mlp for l in ORIG_LAYERS]
ORIG_LN1 = [l.input_layernorm for l in ORIG_LAYERS]
ORIG_LN2 = [l.post_attention_layernorm for l in ORIG_LAYERS]
N = len(ORIG_LAYERS)


class SkipAttention(nn.Module):
    n_out = 2  # recent transformers: (output, weights); older: (output, weights, cache)

    def forward(self, hidden_states, *a, **k):
        out = torch.zeros_like(hidden_states)
        return (out, None) if SkipAttention.n_out == 2 else (out, None, None)


class Identity(nn.Module):
    """Stands in for the RMSNorm of a removed sub-layer (its output only fed that sub-layer)."""
    def forward(self, x, *a, **k):
        return x


class SkipMLP(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def configure(units):
    """Turn the single loaded model into the pruned architecture `units` (in place, reversible)."""
    blocks = {l for t, l in units if t == "block"}
    attn = {l for t, l in units if t == "attn"}
    mlp = {l for t, l in units if t == "mlp"}
    kept, k = [], 0
    for i, layer in enumerate(ORIG_LAYERS):
        layer.self_attn = SkipAttention() if i in attn else ORIG_ATTN[i]
        layer.mlp = SkipMLP() if i in mlp else ORIG_MLP[i]
        layer.input_layernorm = Identity() if i in attn else ORIG_LN1[i]
        layer.post_attention_layernorm = Identity() if i in mlp else ORIG_LN2[i]
        if i in blocks:
            continue
        if i not in attn:
            layer.self_attn.layer_idx = k   # keep the KV cache consistent
            k += 1
        kept.append(layer)
    model.model.layers = nn.ModuleList(kept)
    model.config.num_hidden_layers = len(kept)


def sync():
    if GPU:
        torch.cuda.synchronize()


def make_prompt(n):
    g = torch.Generator().manual_seed(0)   # content does not affect speed; fixed for repeatability
    return torch.randint(100, model.config.vocab_size, (1, n), generator=g).to(DEV)


@torch.no_grad()
def time_once(ids, new_tokens):
    sync(); t0 = time.perf_counter()
    out = model(ids, use_cache=True)
    sync(); t1 = time.perf_counter()
    past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for _ in range(new_tokens):
        out = model(nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    sync(); t2 = time.perf_counter()
    return (t1 - t0) * 1000, (t2 - t1) * 1000 / new_tokens


@torch.no_grad()
def check_correct():
    """Each pruned architecture must give the same logits as zeroing the same units."""
    ids = make_prompt(32)
    for name in names:
        units = VARIANTS[name]
        configure([])
        saved = []
        for t, l in units:
            ws = []
            if t in ("attn", "block"): ws.append(ORIG_ATTN[l].o_proj.weight)
            if t in ("mlp", "block"): ws.append(ORIG_MLP[l].down_proj.weight)
            for w in ws:
                saved.append((w, w.detach().clone())); w.zero_()
        ref = model(ids).logits.float()
        for w, s in saved:
            w.copy_(s)
        for _ in range(2):
            try:
                configure(units); got = model(ids).logits.float(); break
            except ValueError:
                SkipAttention.n_out = 3
        diff = (ref - got).abs().max().item()
        print(f"  check {name:<20} max logit diff vs zeroing = {diff:.3g}")
        assert diff < 5e-2, f"{name}: pruned model does not match zeroing - stop and send this message."
    configure([])


print("Checking that every pruned architecture is correct ...")
check_correct()

rows = []
for L in LENS:
    ids = make_prompt(L)
    for name in names:                      # warm-up every architecture once
        configure(VARIANTS[name]); time_once(ids, 4)
    for r in range(ROUNDS):
        order = names[r % len(names):] + names[:r % len(names)]   # rotate the order every round
        for name in order:
            configure(VARIANTS[name])
            pre, dec = time_once(ids, NEW)
            rows.append(dict(device=DEV, prompt_len=L, round=r, variant=name,
                             prefill_ms=round(pre, 3), decode_ms_per_token=round(dec, 3)))
            print(f"[{DEV} L={L:5d} round {r+1}/{ROUNDS}] {name:<20} prefill={pre:9.2f} ms  decode={dec:7.2f} ms/token",
                  flush=True)
configure([])

df = pd.DataFrame(rows)
full = df[df.variant == "full"].set_index(["prompt_len", "round"])
summ = []
for (L, name), g in df.groupby(["prompt_len", "variant"]):
    f = full.loc[[(L, r) for r in g["round"]]]
    pre_speed = (f.prefill_ms.values / g.prefill_ms.values)            # >1 = faster than full
    dec_speed = (f.decode_ms_per_token.values / g.decode_ms_per_token.values)
    summ.append(dict(device=DEV, prompt_len=L, variant=name,
                     prefill_ms_median=round(statistics.median(g.prefill_ms), 2),
                     decode_ms_median=round(statistics.median(g.decode_ms_per_token), 3),
                     prefill_speedup=round(statistics.median(pre_speed), 3),
                     decode_speedup=round(statistics.median(dec_speed), 3),
                     prefill_saved_ms=round(statistics.median(f.prefill_ms.values - g.prefill_ms.values), 2),
                     decode_saved_ms=round(statistics.median(f.decode_ms_per_token.values - g.decode_ms_per_token.values), 3)))
summ = pd.DataFrame(summ)
summ["variant"] = pd.Categorical(summ.variant, names)
summ = summ.sort_values(["prompt_len", "variant"])

out = args.out or f"speed_models_{DEV}{'_quick' if args.quick else ''}.csv"
df.to_csv(out.replace(".csv", "_raw.csv"), index=False)
summ.to_csv(out, index=False)
info = {"device": DEV, "dtype": str(DTYPE), "torch": torch.__version__, "transformers": transformers.__version__,
        "threads": torch.get_num_threads(), "cpu": platform.processor(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if GPU else None, "new_tokens": NEW, "rounds": ROUNDS,
        "variants": {k: VARIANTS[k] for k in names}}
json.dump(info, open(out.replace(".csv", "_info.json"), "w"), indent=1)
pd.set_option("display.width", 200)
print("\n" + summ.to_string(index=False))
print(f"\nSaved {out}, {out.replace('.csv', '_raw.csv')} and {out.replace('.csv', '_info.json')}")
