# ---- Step 2 core: selection, physical pruning, LoRA data, training, evaluation ----
import math, time, random, json
import torch
import torch.nn as nn

# Per-type latency saved by removing ONE unit (ms), medians from Step 1b timing files.
# decode = per generated token; prefill1024 = reading a 1024-token prompt.
LATENCY_MS = {
    "gpu_decode":      {"attn": 0.69, "mlp": 0.23,  "block": 0.74},   # timing_gpu_v2.csv, prompt 128
    "cpu_decode":      {"attn": 1.56, "mlp": 2.45,  "block": 3.88},   # timing_cpu.csv (avg of 128/1024; block from 1024)
    "gpu_prefill1024": {"attn": 2.22, "mlp": 4.27,  "block": 6.18},   # timing_gpu_v2.csv, prompt 1024
    "cpu_prefill1024": {"attn": 96.6, "mlp": 402.5, "block": 499.1},  # timing_cpu.csv; block = attn + mlp (block median too noisy)
}


def select_shortened_llama(scores, n_blocks):
    """Original criterion: remove the n blocks with the lowest PPL increase."""
    b = sorted([s for s in scores if s["type"] == "block"], key=lambda s: s["delta_ppl"])
    return [("block", s["layer"]) for s in b[:n_blocks]]


def predicted_saving(units, lat):
    return sum(lat[t] for t, _ in units)


def select_deployment_aware(scores, lat, target_ms):
    """Our extension: greedy by eta = dPPL / dt (SPRINT-style ratio) until the predicted
    saving reaches target_ms. A block and its own sub-layers are never both selected."""
    cand = sorted(scores, key=lambda s: max(s["delta_ppl"], 1e-6) / lat[s["type"]])
    chosen, saved = [], 0.0
    blocks, subs = set(), set()
    for s in cand:
        t, l = s["type"], s["layer"]
        if t == "block" and l in subs:     # one of its halves is already gone
            continue
        if t != "block" and l in blocks:   # whole block already gone
            continue
        chosen.append((t, l)); saved += lat[t]
        (blocks if t == "block" else subs).add(l)
        if saved >= target_ms - 1e-9:
            break
    return chosen


class SkipAttention(nn.Module):
    """Replaces a removed attention sub-layer: adds nothing to the residual stream."""
    def forward(self, hidden_states, *args, **kwargs):
        return torch.zeros_like(hidden_states), None


class SkipMLP(nn.Module):
    """Replaces a removed MLP sub-layer."""
    def forward(self, x):
        return torch.zeros_like(x)


def prune_model(model, units):
    """Physically remove blocks and replace removed sub-layers by Skip modules."""
    blocks = {l for t, l in units if t == "block"}
    attn = {l for t, l in units if t == "attn"}
    mlp = {l for t, l in units if t == "mlp"}
    for i, layer in enumerate(model.model.layers):
        if i in attn:
            layer.self_attn = SkipAttention()
        if i in mlp:
            layer.mlp = SkipMLP()
    model.model.layers = nn.ModuleList([l for i, l in enumerate(model.model.layers) if i not in blocks])
    k = 0  # re-number remaining attention layers so the KV cache stays consistent
    for layer in model.model.layers:
        if not isinstance(layer.self_attn, SkipAttention):
            layer.self_attn.layer_idx = k
            k += 1
    n = len(model.model.layers)
    model.config.num_hidden_layers = n
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = list(model.config.layer_types)[:n]
    return model


# ---------------- LoRA data (Alpaca, LLM-Pruner / Shortened LLaMA template) ----------------
def alpaca_prompt(ex):
    if ex.get("input"):
        return ("Below is an instruction that describes a task, paired with an input that provides "
                "further context. Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{ex['instruction']}\n\n### Input:\n{ex['input']}\n\n### Response:\n")
    return ("Below is an instruction that describes a task. Write a response that appropriately "
            f"completes the request.\n\n### Instruction:\n{ex['instruction']}\n\n### Response:\n")


def tokenize_alpaca(ex, tokenizer, cutoff_len, train_on_inputs=False):
    prompt = alpaca_prompt(ex)
    full = tokenizer(prompt + ex["output"], truncation=True, max_length=cutoff_len)["input_ids"]
    if len(full) < cutoff_len:
        full = full + [tokenizer.eos_token_id]
    labels = list(full)
    if not train_on_inputs:
        n_prompt = len(tokenizer(prompt, truncation=True, max_length=cutoff_len)["input_ids"])
        labels[:n_prompt] = [-100] * n_prompt
    return full, labels


def collate(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for r, (x, y) in enumerate(batch):
        ids[r, :len(x)] = torch.tensor(x); lab[r, :len(y)] = torch.tensor(y); att[r, :len(x)] = 1
    return ids, lab, att


def train_lora(model, examples, pad_id, device, steps, micro_bs, accum, lr, warmup, seed, log_every=10):
    """Identical recovery for every variant: same data order, steps, lr, seed."""
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    # linear warm-up, then linear decay to 0 (as in the HF Trainer used by LLM-Pruner / Shortened LLaMA)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup
        else max(0.0, (steps - s) / max(1, steps - warmup)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    idx, log, t0 = 0, [], time.time()
    for step in range(steps):
        tot = 0.0
        for _ in range(accum):
            batch = examples[idx: idx + micro_bs]; idx += micro_bs
            ids, lab, att = collate(batch, pad_id)
            ids, lab, att = ids.to(device), lab.to(device), att.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        log.append(tot)
        if (step + 1) % log_every == 0 or step == 0:
            print(f"    step {step+1:4d}/{steps}  loss {tot:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{time.time()-t0:6.0f}s", flush=True)
    model.eval()
    return log


@torch.no_grad()
def ppl_chunks(model, chunks, device, batch_size=32):
    nll, n = 0.0, 0
    for i in range(0, chunks.shape[0], batch_size):
        b = chunks[i:i + batch_size].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            loss = model(input_ids=b, labels=b).loss.float().item()
        k = b.numel() - b.shape[0]          # tokens that are predicted
        nll += loss * k; n += k
    return math.exp(nll / n)


# ======================= Step 2b additions =======================
# Real per-unit savings (decode, ms per token), derived from the REAL pruned models of Step 4
# (SL = 5 blocks, DA_gpu_decode = 6 attention, DA_cpu_prefill1024 = 7 MLPs), prompt 128.
REAL_LATENCY_MS = {
    "gpu_decode": {"attn": 0.68, "mlp": 0.28, "block": 1.22},   # T4, fp16 (re-measured in step 2b)
    "cpu_decode": {"attn": 0.85, "mlp": 1.82, "block": 2.74},   # laptop CPU, fp32, 4 threads
}


def select_closest(scores, lat, target_ms):
    """Greedy by eta = dPPL/dt, stopping at the prefix whose saving is CLOSEST to the target
    (step 2 stopped only after passing the target, which overshot)."""
    cand = sorted(scores, key=lambda s: max(s["delta_ppl"], 1e-6) / lat[s["type"]])
    chosen, saved, best = [], 0.0, ([], float("inf"))
    blocks, subs = set(), set()
    for s in cand:
        t, l = s["type"], s["layer"]
        if (t == "block" and l in subs) or (t != "block" and l in blocks):
            continue
        chosen.append((t, l)); saved += lat[t]
        (blocks if t == "block" else subs).add(l)
        if abs(saved - target_ms) < best[1]:
            best = (list(chosen), abs(saved - target_ms))
        if saved > target_ms + max(lat.values()):
            break
    return best[0]


class Identity(nn.Module):
    def forward(self, x, *a, **k):
        return x


def prune_model_v2(model, units):
    """Like prune_model, but a removed sub-layer also loses its own RMSNorm (its output only
    fed the removed sub-layer), so sub-layer removal is as 'clean' as block removal.
    Outputs are identical to prune_model; old LoRA adapters still load."""
    attn = {l for t, l in units if t == "attn"}
    mlp = {l for t, l in units if t == "mlp"}
    for i, layer in enumerate(model.model.layers):
        if i in attn:
            layer.input_layernorm = Identity()
        if i in mlp:
            layer.post_attention_layernorm = Identity()
    return prune_model(model, units)


class Switcher:
    """One loaded model that can be switched in place into any pruned architecture (for timing)."""
    def __init__(self, model):
        self.m = model
        self.layers = list(model.model.layers)
        self.attn = [l.self_attn for l in self.layers]
        self.mlp = [l.mlp for l in self.layers]
        self.ln1 = [l.input_layernorm for l in self.layers]
        self.ln2 = [l.post_attention_layernorm for l in self.layers]

    def configure(self, units):
        blocks = {l for t, l in units if t == "block"}
        attn = {l for t, l in units if t == "attn"}
        mlp = {l for t, l in units if t == "mlp"}
        kept, k = [], 0
        for i, layer in enumerate(self.layers):
            layer.self_attn = SkipAttention() if i in attn else self.attn[i]
            layer.input_layernorm = Identity() if i in attn else self.ln1[i]
            layer.mlp = SkipMLP() if i in mlp else self.mlp[i]
            layer.post_attention_layernorm = Identity() if i in mlp else self.ln2[i]
            if i in blocks:
                continue
            if i not in attn:
                layer.self_attn.layer_idx = k; k += 1
            kept.append(layer)
        self.m.model.layers = nn.ModuleList(kept)
        self.m.config.num_hidden_layers = len(kept)

    @torch.no_grad()
    def decode_ms(self, ids, new_tokens):
        dev = ids.device.type
        sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
        out = self.m(ids, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        sync(); t0 = time.perf_counter()
        for _ in range(new_tokens):
            out = self.m(nxt, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        sync()
        return (time.perf_counter() - t0) * 1000 / new_tokens

    def time_variants(self, variants, ids, rounds=10, new_tokens=64):
        """Interleaved rounds; returns {name: median ms/token} and {name: median saving vs full}."""
        import statistics
        names = list(variants)
        for n in names:
            self.configure(variants[n]); self.decode_ms(ids, 4)
        rec = {n: [] for n in names}; full = []
        for r in range(rounds):
            self.configure([]); full.append(self.decode_ms(ids, new_tokens))
            for n in names[r % len(names):] + names[:r % len(names)]:
                self.configure(variants[n]); rec[n].append(self.decode_ms(ids, new_tokens))
            self.configure([]); full.append(self.decode_ms(ids, new_tokens))
        self.configure([])
        fpair = [(full[2 * r] + full[2 * r + 1]) / 2 for r in range(rounds)]
        ms = {n: statistics.median(v) for n, v in rec.items()}
        saved = {n: statistics.median([f - x for f, x in zip(fpair, rec[n])]) for n in names}
        return ms, saved, statistics.median(full)
