# RecFormer - Learning Language Representations for Sequential Recommendation

Replication of **"Text Is All You Need: Learning Language Representations for Sequential Recommendation"** (KDD 2023).

Paper: [arxiv.org/abs/2305.13731](https://arxiv.org/abs/2305.13731)

## Table of Contents

- [Setup](#setup)
- [Data Preparation](#data-preparation)
- [Pretraining](#pretraining)
- [Finetuning](#finetuning)
- [Inference](#inference)
- [Citation](#citation)

## Setup

### Requirements

- Python 3.10+
- CUDA-compatible GPU (recommended)

### Install Dependencies

```bash
pip install torch==2.0.0 pytorch-lightning==2.0.0 transformers==4.28.0 deepspeed==0.9.0 tqdm
```

## Data Preparation

### Pretrain Data

8 Amazon categories are used for pretraining (7 train + 1 validation). Download raw data from [Amazon Reviews](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).

```bash
cd pretrain_data
# Set META_ROOT and SEQ_ROOT in the scripts first
python meta_data_process.py
python interaction_data_process.py
```

Or download processed data: [Google Drive](https://drive.google.com/file/d/11wTD3jMoP_Fb5SlHfKr28NIMCnG_jOpy/view?usp=sharing)

### Finetune Data

6 Amazon categories for evaluation. Download raw `.gz` files from [Amazon Reviews](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).

```bash
cd finetune_data
python process.py \
    --meta_file_path meta_Industrial_and_Scientific.json.gz \
    --file_path Industrial_and_Scientific_5.json.gz \
    --output_path Scientific
```

Or download all processed data: [Google Drive](https://drive.google.com/file/d/123AHjsvZFTeT_Mhfb81eMHvnE8fbsFi3/view?usp=sharing).

After download, extract into `finetune_data/`. You should have folders like `finetune_data/Scientific/` containing `train.json`, `val.json`, `test.json`, `smap.json`, `meta_data.json`.

### Pretrained Checkpoints

Download and place into `pretrain_ckpt/`:

| Model | Link |
|---|---|
| RecformerModel | [Download](https://drive.google.com/file/d/1aWsPLLgBaO51mPqzZrNdPmlBkMEZ-naR/view?usp=sharing) |
| RecformerForSeqRec | [Download](https://drive.google.com/file/d/1BEboY3NxAUOBe6YwYZ_RsQ4BR6IIbl0-/view?usp=sharing) |

```bash
mkdir -p pretrain_ckpt
# Place downloaded checkpoints here:
# pretrain_ckpt/recformer_ckpt.bin
# pretrain_ckpt/seqrec_pretrain_ckpt.bin
```

## Pretraining

### Step 1: Prepare Longformer checkpoint

```bash
python save_longformer_ckpt.py
```

This saves an adjusted Longformer checkpoint to `longformer_ckpt/longformer-base-4096.bin`.

### Step 2: Pretrain

```bash
bash lightning_run.sh
```

### Step 3: Convert checkpoint

If using `deepspeed_stage_2`, first convert the zero checkpoint:

```bash
cd <checkpoint_folder>
python zero_to_fp32.py . pytorch_model.bin
```

Then convert to PyTorch format (set the 4 paths inside the script first):

```bash
python convert_pretrain_ckpt.py
```

## Finetuning

Run two-stage finetuning on a dataset (e.g., `Scientific`):

```bash
python finetune.py \
    --pretrain_ckpt pretrain_ckpt/seqrec_pretrain_ckpt.bin \
    --data_path finetune_data/Scientific \
    --num_train_epochs 128 \
    --batch_size 16 \
    --device 0 \
    --fp16 \
    --finetune_negative_sample_size -1
```

Use `--device -1` for CPU.

The best checkpoint is saved to `checkpoints/Scientific/best_model.bin`.

### Finetuning Arguments

| Argument | Default | Description |
|---|---|---|
| `--pretrain_ckpt` | required | Pretrained RecformerForSeqRec checkpoint |
| `--data_path` | required | Path to dataset folder |
| `--output_dir` | `checkpoints` | Output directory for checkpoints |
| `--num_train_epochs` | `16` | Max training epochs per stage |
| `--batch_size` | `16` | Batch size |
| `--learning_rate` | `5e-5` | Learning rate |
| `--device` | `0` | GPU id (`-1` for CPU) |
| `--fp16` | off | Enable mixed precision training |
| `--finetune_negative_sample_size` | `1000` | Negative samples (`-1` for full softmax) |
| `--fix_word_embedding` | off | Freeze word embeddings |

## Inference

### Evaluate on test set

```bash
python inference.py \
    --ckpt checkpoints/Scientific/best_model.bin \
    --data_path finetune_data/Scientific \
    --batch_size 16 \
    --device 0
```

Output: NDCG@10, NDCG@50, Recall@10, Recall@50, MRR, AUC

### Predict next item for a user

```bash
python inference.py \
    --ckpt checkpoints/Scientific/best_model.bin \
    --data_path finetune_data/Scientific \
    --mode predict \
    --user_id 0 \
    --top_k 10 \
    --device 0
```

This shows:
1. The user's interaction history with item titles
2. The ground truth next item (if available)
3. Top-K predicted items with scores

Use `--device -1` for CPU.

### Inference Arguments

| Argument | Default | Description |
|---|---|---|
| `--ckpt` | required | Finetuned model checkpoint path |
| `--data_path` | required | Dataset folder path |
| `--mode` | `eval` | `eval` for test metrics, `predict` for next-item prediction |
| `--user_id` | auto | User id for predict mode (picks first test user if omitted) |
| `--top_k` | `10` | Number of top items in predict mode |
| `--batch_size` | `16` | Batch size for evaluation |
| `--device` | `0` | GPU id (`-1` for CPU) |

## Quick Start (End-to-End)

```bash
# 1. Install dependencies
pip install torch==2.0.0 pytorch-lightning==2.0.0 transformers==4.28.0 deepspeed==0.9.0 tqdm

# 2. Download processed finetune data and extract to finetune_data/
# https://drive.google.com/file/d/123AHjsvZFTeT_Mhfb81eMHvnE8fbsFi3/view?usp=sharing

# 3. Download pretrained checkpoint and place in pretrain_ckpt/
# https://drive.google.com/file/d/1BEboY3NxAUOBe6YwYZ_RsQ4BR6IIbl0-/view?usp=sharing
mkdir -p pretrain_ckpt

# 4. Finetune on Scientific dataset
python finetune.py \
    --pretrain_ckpt pretrain_ckpt/seqrec_pretrain_ckpt.bin \
    --data_path finetune_data/Scientific \
    --num_train_epochs 128 \
    --batch_size 16 \
    --device 0 \
    --fp16 \
    --finetune_negative_sample_size -1

# 5. Evaluate
python inference.py \
    --ckpt checkpoints/Scientific/best_model.bin \
    --data_path finetune_data/Scientific \
    --device 0

# 6. Predict next item for a user
python inference.py \
    --ckpt checkpoints/Scientific/best_model.bin \
    --data_path finetune_data/Scientific \
    --mode predict \
    --user_id 0 \
    --top_k 10 \
    --device 0
```

## Citation

```bibtex
@article{Li2023TextIA,
  title={Text Is All You Need: Learning Language Representations for Sequential Recommendation},
  author={Jiacheng Li and Ming Wang and Jin Li and Jinmiao Fu and Xin Shen and Jingbo Shang and Julian McAuley},
  journal={Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year={2023}
}
```
# recformer_reccomend
