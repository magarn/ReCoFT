# ReCoFT

Official implementation of **ReCoFT: Capturing Projected Output Corrections with
Residual-Guided Parameter Selection**, accepted at **AAAI 2027**.

ReCoFT selects complementary weight columns across attention projections under a
shared parameter budget. This guide reproduces the LLaMA2-7B commonsense experiment.

## Installation

Requires Linux, Python 3.10, a CUDA 12.4-compatible toolchain, and BF16-capable NVIDIA GPUs.

```bash
git clone https://github.com/magarn/ReCoFT.git
cd ReCoFT

conda create -n recoft python=3.10 -y
conda activate recoft
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Model and data

Prepare the pretrained [LLaMA2-7B base model](https://huggingface.co/meta-llama/Llama-2-7b-hf),
including its tokenizer, and replace `/path/to/Llama-2-7b-hf` below with the local directory.

Training and evaluation data are provided by [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters):

- Training: [Commonsense-170K](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/commonsense_170k.json).
- Evaluation: [eight commonsense datasets](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset).

```bash
mkdir -p data
git clone https://github.com/AGI-Edgerunners/LLM-Adapters.git data/LLM-Adapters
git -C data/LLM-Adapters checkout --detach 816657208af4db747803f87ba40a4c71383fed7a
```

## Training

Run LLaMA2-7B with a **0.42% parameter budget**. The reference setup uses
4 × H100 80 GB GPUs and a global batch size of 64.

```bash
MODEL_PATH=/path/to/Llama-2-7b-hf \
TRAIN_DATA_PATH=./data/LLM-Adapters/ft-training_set/commonsense_170k.json \
OUTPUT_ROOT=./outputs/llama2-7b-recoft-042 \
GPU_IDS=0,1,2,3 \
BATCH_SIZE=16 \
MAX_SEQ_LEN=512 \
LR=1e-4 \
PARAMETER_RATIO=0.0042 \
ENERGY_BETA=1.0 \
bash scripts/train.sh
```

The script uses 3 epochs, BF16, seed 1234, 100 warm-up updates, and 256 calibration
examples. The three epochs include warm-up. The parameter budget applies to the
active weight columns in the subsequent sparse phase.

The saved model and tokenizer are available in
`outputs/llama2-7b-recoft-042/best_model/`.

## Evaluation

```bash
MODEL_PATH=./outputs/llama2-7b-recoft-042/best_model \
EVAL_DATA_PATH=./data/LLM-Adapters/dataset \
OUTPUT_ROOT=./outputs/llama2-7b-recoft-042/evaluation \
GPU_IDS=0,1,2,3 \
bash scripts/evaluate.sh
```

The script evaluates BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, and
OBQA with deterministic 4-beam decoding.

Per-task accuracy is printed, and predictions are saved to
`<OUTPUT_ROOT>/<dataset>/model_predictions.jsonl`. **AVG** is the arithmetic mean
of the eight unrounded task accuracies, computed from the saved predictions.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{chang2027recoft,
  title     = {{ReCoFT}: Capturing Projected Output Corrections with Residual-Guided Parameter Selection},
  author    = {Chang, Jie and Wang, Wei and Gao, Jing},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
