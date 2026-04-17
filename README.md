# Bi-LoRA: Efficient Sharpness-Aware Minimization for Fine-tuning Large-Scale Models (ICLR 2026)

Our code framework is built upon [LoRA-GA](https://github.com/Outsider565/LoRA-GA).

Implementation of **Bi-LoRA**. Bi-LoRA augments standard LoRA with an auxiliary low-rank branch that performs an explicit ascent step in parameter space. The primary branch (`lora1`) is optimized for task adaptation, while the decoupled auxiliary branch (`lora2`) models bounded adversarial perturbations in a broader space for sharpness-aware training. Together, they yield a practical single-step descent-ascent approximation to SAM, improving generalization without the double-forward overhead of standard SAM.

<p align="center">
  <img src="resource/figures/bi_lora_framework.png" alt="Bi-LoRA framework" width="720"/>
  <br><em>Overview of Bi-LoRA</em>
</p>

The two branches of Bi-LoRA are:

1. **lora1 (minimizer)** for task adaptation: rank `r1`, updated by gradient descent on the task loss, kept at inference time.
2. **lora2 (maximizer)** for sharpness optimization: rank `r2`, updated by gradient ascent with per-step norm constraint `rho`, discarded at inference time.

During training, the effective adapter is `lora1 + lora2`; at inference only `lora1` is kept, so Bi-LoRA has exactly the same inference-time cost as vanilla LoRA.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Bi-LoRA on MetaMathQA (Llama-2-7B)

```bash
bash scripts/run_metamath.sh
```

### Evaluation

```bash
python eval_gsm8k.py --model_name <path-to-checkpoint>
```

## Citation
If you find this work useful, please cite:
```
@inproceedings{
liu2026bilora,
title={Bi-Lo{RA}: Efficient Sharpness-Aware Minimization for Fine-Tuning Large-Scale Models},
author={Yuhang Liu and Tao Li and Zhehao Huang and Zuopeng Yang and Xiaolin Huang},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=zoYPlgX1bH}
}
```