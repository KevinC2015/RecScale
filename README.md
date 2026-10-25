<div align="center">
  <img src="./assets/recscale_logo.png" width="600"/>

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c)](https://pytorch.org/) [![License](https://img.shields.io/badge/license-Apache--2.0-green)](./LICENSE) [![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](../../issues)

  <h1>RecScale: Stack Less, Loop More</h1>
  <h4>Rethinking Depth for Large-Scale Recommender Systems</h4>
</div>

------
RecScale is a sequential recommender that achieves the effective depth of a deep model by repeatedly applying a small set of unique encoder blocks (*depth recurrence*). Each loop iteration has its own low-rank (LoRA) adapter, allowing the shared weights to specialize for each pass. The looping scheme is backbone-agnostic and is implemented here for two encoder backbones: **HSTU** and **Mamba-2**.

# Experiment Atlas

Explore the fixed-depth parameter–performance comparisons and ablations in [the interactive experiment artifact](docs/experiments/README.md). Download [the standalone HTML](docs/experiments/experiment-atlas.html) to open it locally, or inspect [the results CSV](docs/experiments/results.csv).

# 🛠️ Installation

Validated on Python 3.12, and CUDA 12.x. Follow the steps in order:

```bash
# 1. Fresh conda env
conda create -n recscale python=3.12 -y
conda activate recscale

# 2. Install PyTorch first, choosing the CUDA variant that matches your nvcc
#    major version (nvcc --version). For CUDA 12.x:
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# 3. Install the remaining dependencies from the repository root.
#    --no-build-isolation is required: mamba-ssm builds against the PyTorch
#    version installed in step 2.
pip install -r requirements.txt --no-build-isolation

# 4. Optional (faster Mamba-2 convolution kernel; requires nvcc; skip if
#    unavailable—training automatically uses a slower, unfused path):
CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install causal-conv1d --no-build-isolation
```

If you use a different PyTorch version, install the matching `fbgemm_gpu` version. Compatible pairs are listed in `requirements.txt`; mismatched versions fail at import time with loader errors.

# 📦 Data Preparation

Download and preprocess all five datasets. 
```bash
mkdir -p tmp && python3 preprocess_public_data.py
```

To preprocess a single dataset:

```bash
mkdir -p tmp && python3 -c "from generative_recommenders.research.data.preprocessor import get_common_preprocessors as g; g()['amzn-electronics'].preprocess_rating()"
```

Each run writes model-ready sequences to `tmp/<dataset>/sequential_format.csv`: user IDs with aligned item, rating, and timestamp sequences. Users and items with fewer than five interactions are filtered.

Supported datasets:

| Dataset            | Source                        | `max_seq_len` |
| ------------------ | ----------------------------- | ------------: |
| `ml-20m`           | MovieLens 20M                 |           200 |
| `amzn-books`       | Amazon Reviews Books          |            50 |
| `amzn-electronics` | Amazon Reviews Electronics    |            50 |
| `amzn-movies-tv`   | Amazon Reviews Movies and TV  |            50 |
| `amzn-cds-vinyl`   | Amazon Reviews CDs and Vinyl  |            50 |

# 🚀 Training

Run these commands from the repository root. All examples use Amazon Books on a single GPU:

```bash
# Loop + per-loop LoRA adapters (rank 4)
CUDA_VISIBLE_DEVICES=0 python3 main.py --gin_config_file=configs/amzn-books/hstu-loop-lora-layer.gin
```

Any Gin parameter can be overridden from the command line. This is how sweep points are reproduced from the canonical configs:

```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --gin_config_file=configs/amzn-books/hstu-loop-layer.gin \
  --gin_param="hstu_encoder.num_blocks=1" \
  --gin_param="hstu_encoder.num_loops=16"
```

### Multi-GPU training (DDP)

`main.py` automatically starts one DistributedDataParallel process per visible GPU with the NCCL backend; no `torchrun` is needed. Expose more GPUs as follows:

```bash
# 4-GPU data-parallel training
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 main.py --gin_config_file=configs/ml-20m/hstu-huge.gin
```

Things to know when scaling out:

- **Batch size is per GPU.** `train_fn.local_batch_size` applies to each rank, so the global batch size is `local_batch_size × num_GPUs`. The provided configs were tuned for a single GPU. When training on N GPUs, either divide `local_batch_size` by N to keep the global batch size and learning-rate behavior identical, or leave it unchanged and consider scaling `train_fn.learning_rate` for the N× larger global batch size.
- **Evaluation and checkpointing run on rank 0.** Metrics are aggregated across ranks. Checkpoints saved from a multi-GPU run can be resumed with any GPU count.
- **Ports.** Each job needs a unique `--master_port` (default 12355) when several jobs share a machine.

**Optimizer.** All configs train with Muon (`train_fn.optimizer = "muon"`, i.e. `torch.optim.Muon`, PyTorch ≥ 2.9). Muon updates the 2-D weight matrices inside the encoder blocks, while AdamW updates everything else (embeddings and 1-D parameters). Set `train_fn.optimizer = "adamw"`.

**Resuming.** Checkpoints are written to `ckpts/` every `train_fn.save_ckpt_every_n` epochs and at the end of training. They include the epoch, step counter, model state, and optimizer state:

```
train_fn.resume_ckpt_path = "ckpts/ml-20m-l200/<model_desc>_ep100"
```

**Optional performance flags.** These flags are disabled by default; validate metric parity before using them for published results:

- `train_fn.compile_model = True` wraps the attention stack in `torch.compile`; the first steps are slower while kernels compile.
- `hstu_encoder.autocast_dtype = "bfloat16"` (or `"float16"`) runs the HSTU layers under `torch.autocast`, with layer norms kept in fp32. This changes numerics; bf16 is usually safe on A100/H100-class GPUs but is not bitwise equivalent to the default fp32 (+ TF32) path.

# 📊 Evaluation

Training writes TensorBoard summaries under `exps/` and checkpoints under `ckpts/`. Evaluation reports hit rate (HR@k), normalized discounted cumulative gain (NDCG@k), and mean reciprocal rank (MRR):

```bash
tensorboard --logdir exps/ --port 24001 --bind_all
```

# References

- [Meta: Generative Recommenders](https://github.com/meta-recsys/generative-recommenders)
- [Mamba2: Transformers are SSM](https://github.com/state-spaces/mamba)
- [Looped Transformers](https://proceedings.mlr.press/v202/giannou23a.html)



# License

This codebase is licensed under the Apache License 2.0, as described in the [LICENSE](LICENSE) file.
