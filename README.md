# WONDA

**Curating verifier output into training data that teaches small language models to speed up program verification.**

Official code for *Not All Invariants Are Equal: Curating Training Data to Accelerate Program Verification with SLMs* (ICML 2026).

[![ICML 2026](https://img.shields.io/badge/ICML-2026-4C2F7A.svg)](https://proceedings.mlr.press/v306/pinto26a.html)
[![arXiv](https://img.shields.io/badge/arXiv-2603.15510-b31b1b.svg)](https://arxiv.org/abs/2603.15510)
[![Models](https://img.shields.io/badge/🤗-Models-yellow.svg)](https://huggingface.co/collections/idopinto/wonda-models)
[![Datasets](https://img.shields.io/badge/🤗-Datasets-yellow.svg)](https://huggingface.co/collections/idopinto/wonda-datasets)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**[Paper](https://proceedings.mlr.press/v306/pinto26a.html) · [Project Page](https://idopinto.github.io/wonda-project-page/) · [Models](https://huggingface.co/collections/idopinto/wonda-models) · [Datasets](https://huggingface.co/collections/idopinto/wonda-datasets) · [Citation](#citation)**

**TL;DR:** Symbolic verifiers produce correct but bloated loop invariants that make poor training data. **WONDA** curates them into compact, provably correct invariants, and small models fine-tuned on that data get much better at speeding up program verification:

- **~2× correctness and speedup** for Qwen3-4B/8B, **~3×** for Llama-3.1-8B
- **Qwen3-4B** beats a model **20× its size** and matches GPT-OSS-120B on end-to-end verification time
- **Qwen3-14B** matches **GPT-5.2** on end-to-end verification time, with no test-time compute overhead

![WONDA pipeline overview](figures/pipe_figure.png)

## Results

Hard split of InvBench (n = 123), mean over 3 runs. Base → fine-tuned on WONDA data.

| Model | Correct (%) | Speedup rate (%) | End-to-end VBP (s) ↓ |
|---|---|---|---|
| Qwen3-4B | 22.8 → **44.4** | 11.1 → **24.7** | 185.7 → **165.7** |
| Qwen3-8B | 23.8 → **42.8** | 10.8 → **21.7** | 181.7 → **166.7** |
| Qwen3-14B | 36.3 → **43.4** | 13.6 → **18.4** | 183.6 → **162.9** |
| Llama-3.1-8B | 14.9 → **45.5** | 5.4 → **18.4** | 186.4 → **169.2** |
| Mistral-7B | 18.4 → **31.4** | 7.3 → **16.0** | 186.9 → **169.4** |
| *GPT-5.2 (reference)* | *72.4* | *37.1* | *163.4* |

Verifier-only baseline: 193 s. Full tables and ablations are in the [paper](https://proceedings.mlr.press/v306/pinto26a.html).

![WONDA evaluation overview](figures/vbs_figure.png)

## Installation

### Prerequisites

- Python 3.13+
- CUDA-compatible GPU (we used L40S or H200)
- [uv](https://github.com/astral-sh/uv) package manager
- [UAutomizer](https://zenodo.org/records/14209043) (for verification)
- [runlim](https://github.com/arminbiere/runlim) (for time/memory limits during verification)
- [Weights & Biases (W&B)](https://wandb.ai) account (optional but recommended): we use **wandb** for experiment tracking when training fine-tuned models, and [W&B Weave](https://docs.wandb.ai/weave) for evaluation observability; a W&B account gives you the full experience.

### Setup

```bash
# Clone the repository
git clone https://github.com/idopinto/wonda.git
cd wonda

# Install dependencies
uv sync

# Install dev dependencies (optional)
uv sync --extra dev
```

### Environment variables

Copy `.env.example` to `.env` and fill in any credentials you need:

```bash
cp .env.example .env
# Edit .env with your API keys (OpenAI, Together, OpenRouter, HuggingFace, W&B, etc.)
```

Variables are optional and depend on what you run: API keys for external model backends, `HF_TOKEN` for private models or pushing to the Hub, `WANDB_API_KEY` for experiment tracking. See `.env.example` for the full list.

### UAutomizer Setup

Download and extract [UAutomizer (0.3.0-dev-d790fec)](https://zenodo.org/records/14209043) to `tools/UAutomizer25/`. The framework expects the following structure:

```
tools/
└── UAutomizer25/
    └── Ultimate.py
```
Other releases can be found here:
https://fm-tools.sosy-lab.org/#tool-uautomizer

### Runlim Setup

Build or install [runlim](https://github.com/arminbiere/runlim) and place the `runlim` binary at `tools/runlim/runlim`. It is used to enforce time and memory limits when running the verifier (e.g. for evaluation and dataset building).


## Try it in a few lines

After installation (run from the repo root), generate an invariant without the verifier:

```python
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "idopinto/Wonda-Qwen3-4B-Instruct-2507-V2-gt2-e2"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

prompts = yaml.safe_load(open("configs/eval/prompts/wonda.yaml"))
program = """
int main() {
  int n = __VERIFIER_nondet_int();
  int i = 0, sum = 0;
  while (i < n) {
    INVARIANT_MARKER_1();
    sum += i; i++;
  }
  assert(2 * sum == n * (n - 1) || n <= 0);
}
"""
messages = [
    {"role": "system", "content": prompts["per_marker_system_prompt"]},
    {"role": "user", "content": prompts["per_marker_user_prompt_template"].format(
        program=program, target_marker="INVARIANT_MARKER_1")},
]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(inputs, max_new_tokens=256)
print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
```

## Quick Start (full evaluation)

After [installation](#installation), run a 5-instance smoke test of the fine-tuned model with the verifier in the loop:

```bash
uv run -m wonda.eval.run_multi_eval multi_run.num_runs=1 dataset.limit=5 \
  weave.skip_weave=true weave.test_mode=true \
  models=qwen3_0.6b_nt models.eval_ft_model=true models.ft_model.sft_version="v2.2"
```

More models (GPT-5.2, base models) and full benchmark runs are in [wonda/eval/README.md](wonda/eval/README.md).

## Reproducing Paper Results

### 1. Data Preparation

All datasets are on HuggingFace (see the [Wonda collection](https://huggingface.co/collections/idopinto/wonda) for the full list). See [wonda/preprocess/README.md](wonda/preprocess/README.md) for dataset details and how to rebuild them.

### 2. Training

We release fine-tuned Qwen3 (non-think) models on HuggingFace; training uses LoRA and the WONDA SFT datasets. See [wonda/train/README.md](wonda/train/README.md) for released models and how to train your own.

### 3. Evaluation

We run multi-trial evaluation and report the metrics described in the paper. The metrics (validation, correctness, usefulness, VBS, speedup, etc.) are implemented and explained in [wonda/eval/inv_gen_scorer.py](wonda/eval/inv_gen_scorer.py). See [wonda/eval/README.md](wonda/eval/README.md) for the evaluation process, models used in the paper, and how to run evaluations.

## Project Structure

```
wonda/
├── configs/
│   ├── eval/           # Evaluation configs (Hydra), incl. model configs in models/
│   ├── train/          # Training configs (qwen3_0.6b … qwen3_14b)
│   └── preprocess/     # Preprocessing configs (build_eval_dataset, build_sft_dataset, wonda_data_pipeline)
├── scripts/
│   ├── eval/           # SLURM scripts: run_multi_eval.sbatch
│   ├── train/          # SLURM scripts: train_qwen.sbatch, train_and_eval_qwen.sbatch
│   └── preprocess/     # SLURM/shell: build_eval_dataset.sbatch, build_raw_train_dataset.sbatch, wonda_pipeline.sbatch, build_sft_dataset.sh
├── wonda/              # Main package
│   ├── core/           # AST and property utilities (ast_program.py, property.py)
│   ├── eval/           # Evaluation pipeline
│   │   ├── evaluate.py, run_multi_eval.py, inv_gen_scorer.py
│   │   ├── decision_procedure.py, eval_data.py, validate.py, aggregate_results.py
│   │   └── models/     # Model backends (qwen_model, oss_model, open_router_model, vllm_model, etc.)
│   ├── preprocess/     # WONDA data curation pipeline
│   │   ├── build_eval_dataset.py, build_raw_train_dataset.py, build_sft_dataset.py
│   │   ├── wonda_pipeline.py, baseline_dataset_common.py
│   │   └── gt_invariant_normalization.py, gt_invariant_simplification.py
│   ├── train/          # Training: train_qwen.py, data_utils.py, train_utils.py
│   └── verifiers/      # UAutomizer wrapper (uautomizer.py)
├── tests/              # Test suite (see [tests/README.md](tests/README.md))
└── tools/              # UAutomizer and runlim (see Installation)
```

## Testing

See **[tests/README.md](tests/README.md)** for how to run the test suite, what to run, and a summary of test modules.

## Citation
If you use WONDA or find our work helpful in your research, please cite our paper:

```bibtex
@InProceedings{pmlr-v306-pinto26a,
  title     = {Not All Invariants Are Equal: Curating Training Data to Accelerate Program Verification with {SLM}s},
  author    = {Pinto, Ido and Elboher, Yizhak Yisrael and Wu, Haoze and Narodytska, Nina and Katz, Guy},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {98884--98902},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/pinto26a.html}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
