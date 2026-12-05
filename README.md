# The Best Part to Prune Depends on the Hardware

**Deployment-aware structured pruning of TinyLlama-1.1B**
Layane Kanso, Lebanese American University. COE 749 Advanced Large Language Models, final project (Fall 2026).

This repository contains the code, removed-unit lists, timing logs and results for the paper.
It replicates the perplexity-based block pruning of **Shortened LLaMA** (Kim et al., 2024) on
TinyLlama-1.1B and extends it with a **deployment-aware** selection that ranks 66 candidate units
(22 blocks, 22 attention sub-layers, 22 MLP sub-layers) by

```
η_d(u) = ΔPPL(u) / Δt_d(u)
```

the perplexity increase per millisecond of decode time saved on the target device `d`
(Tesla T4 GPU or a laptop CPU).

## Main results

Decode time saved per generated token (batch 1, 128-token prompt), measured on pruned models:

| Unit | GPU (T4, fp16) | CPU (laptop, fp32, 4 threads) |
|---|---|---|
| Attention sub-layer | 0.68 ms | 0.85 ms |
| MLP sub-layer | 0.28 ms | 1.82 ms |
| Whole block | 1.22 ms | 2.74 ms |

At matched measured speed, after identical LoRA recovery:

- **GPU:** our models remove only attention sub-layers and reach 4.7–8.5 lower WikiText-2 perplexity and
  1.4–2.4 points higher 7-task zero-shot accuracy than Shortened LLaMA, keeping 13–15% more parameters.
- **CPU:** perplexity is comparable to Shortened LLaMA (0.1–1.2 lower); accuracy is 1.6–2.1 points lower, almost all on BoolQ.
- **Swap test:** GPU-selected models lose their advantage on the CPU (up to 3.2 higher perplexity than block pruning).
- **Ablation:** ranking by ΔPPL alone (ignoring latency) is the worst rule on the CPU (PPL 45.5 vs 26.6 at 1.22×).

Full numbers: [`results/final_table.csv`](results/final_table.csv) and [`results/accuracy_summary.csv`](results/accuracy_summary.csv).

## Repository structure

```
src/
  step2_core.py        selection (Shortened LLaMA and deployment-aware), pruning, LoRA training, perplexity
  time_models.py       times full and pruned models in interleaved rounds (GPU or CPU)
  time_units.py        single-unit timing used in the first latency estimates
notebooks/             Colab notebooks, in the order they were run
  01_scoring_replication.ipynb   ΔPPL of all 66 units (official Shortened LLaMA setup)
  02_unit_timing_gpu.ipynb       first single-unit GPU timing
  03_prune_lora.ipynb            pruning + LoRA recovery + WikiText-2 perplexity
  04_matched_speed_curves.ipynb  curve of models on both devices, timing of real pruned models
  05_model_speed_gpu.ipynb       GPU speed of the first pruned models
  06_ablation_accuracy.ipynb     ablation models + lm-eval accuracy + demo answers
  07_second_seed.ipynb           repeat of four models with seed 42
results/               final tables, removed-unit lists (variants_*.json), seed comparison
  gpu_step2b/          ΔPPL scores, measured per-unit latencies, GPU curve results, run settings
  timing/              raw GPU/CPU timing tables and environment info
logs/                  raw CPU timing logs (main run and ablation run)
figures/               figures used in the paper
```

## Reproducing

1. **GPU steps (Google Colab, T4 runtime):** run the notebooks in `notebooks/` in order.
   Notebooks 03–07 save to Google Drive (`/content/drive/MyDrive/coe749_step2`) so a disconnected session can resume.
2. **CPU timing (laptop):**
   ```bash
   pip install torch transformers pandas
   python src/time_models.py --device cpu --threads 4 --rounds 10 --variants_file results/variants_all.json
   python src/time_models.py --device cpu --threads 4 --rounds 10 --variants_file results/variants_ablation_cpu.json
   ```
   Speed-up is the median, over rounds, of (full-model time / pruned-model time) measured in the same round.

## Settings

| Item | Setting |
|---|---|
| Model | `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` |
| ΔPPL calibration | BookCorpus, 10 samples × 128 tokens, seed 1234 |
| LoRA | r = 8, α = 16, dropout 0.05, all 7 projections, lr 1e-4, 20 warm-up steps, 200 steps × batch 64, cutoff 256, `yahma/alpaca-cleaned` |
| Perplexity | WikiText-2 test, 128-token chunks |
| Accuracy | lm-evaluation-harness, zero-shot, BoolQ, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OpenBookQA, 1,000 examples per task |
| Timing | batch 1, prompt 128, greedy; GPU fp16, 64 new tokens; CPU fp32, 4 threads, 32 new tokens; 10 interleaved rounds |
| Seeds | 1234 (all models); 42 (SL4, SL5, DA_gpu_decode, DAg4) |

LoRA adapters are not included because of their size; every model can be rebuilt from its unit list in
`results/variants_all.json` with the notebooks.

## References

- B.-K. Kim et al., "Shortened LLaMA: Depth Pruning for Large Language Models with Comparison of Retraining Methods," arXiv:2402.02834, 2024.
- S. Park et al., "Accurate Sublayer Pruning for Large Language Models by Exploiting Latency and Tunability Information" (SPRINT), IJCAI 2025.
- P. Zhang et al., "TinyLlama: An Open-Source Small Language Model," arXiv:2401.02385, 2024.
