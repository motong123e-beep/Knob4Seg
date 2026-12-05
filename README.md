# Knob4Seg

**Coarse–Fine Dual-Branch Visual Token Unmixing for Remote Sensing Reasoning Segmentation**

> Manuscript under review, 2026.
> **Code release preview.** The core implementation (confidence boundary renderer, token-level coverage field, fine-branch losses) is withheld until the paper is accepted. See [NOTICE.md](NOTICE.md).

---

## 1. What this repository is

This repository accompanies the manuscript above. It contains the training and evaluation entry points, configuration files, data-format documentation and the official metric implementation, so that the experimental protocol can be inspected and reproduced once the model code is released.

The model itself is exposed through one interface:

```python
from knob4seg.model import build_model
model = build_model(cfg)   # currently raises NotImplementedError
```

Until acceptance, `build_model` raises a descriptive error. Everything else — CLI, configs, dataset manifest handling, metric computation, checkpoint/log layout — is complete and matches the internal research code.

## 2. Method (abstract level)

Remote sensing reasoning segmentation asks a model to turn an open-ended instruction into a pixel mask. Existing multimodal large models compress an image into visual tokens and assign one foreground value per token, so structure inside a token is lost. The loss is uneven: large objects waste computation on their interiors, while small objects lose accuracy at their boundaries.

Knob4Seg splits mask rendering into two branches:

- **Coarse branch** keeps the scene-level semantics and an initial mask from the mask decoder.
- **Fine branch** works only on tokens that the model considers boundary tokens. Inside such a token, a sub-cell coverage field represents structure, from which a graded boundary confidence is derived. A confidence boundary renderer (CBR) then refines the token with an anchor plus a residual fine head.
- The two branches are blended by boundary confidence. At inference, a single threshold τ controls how many tokens enter the fine branch — no retraining or parameter change is required.

<p align="center">
  <img src="docs/figures/method_overview.png" width="880" alt="Knob4Seg overview">
</p>

*Overview of Knob4Seg. The coarse branch produces the preliminary mask; CBR refines only boundary tokens; the two are combined by boundary confidence.*

## 3. Results (reported in the manuscript)

gIoU / cIoU, best score per benchmark:

| Benchmark | Setting | Knob4Seg-2B |
|---|---|---|
| LaSeRS | macro average over 9 test subsets | **76.8 / 82.8** |
| RRSIS-D | single-target explicit referring | **69.2 / 78.3** |
| EarthReason | implicit reasoning segmentation | **75.6 / 71.2** |

On LaSeRS the 2B model exceeds SELF1E-8B and FIRM-4B on the macro average; on RRSIS-D and EarthReason it is on par with 4B-scale methods. Full baseline tables and ablation results are in the manuscript.

### Qualitative comparison

Single-target samples (left to right: input, ground truth, SegEarth-R2-3B, SELF1E-8B, w/o CBR, Knob4Seg-2B):

<p align="center">
  <img src="docs/figures/qualitative_single.png" width="880" alt="Qualitative comparison, single target">
</p>

Multi-target samples (same columns; the last column is our 2B model):

<p align="center">
  <img src="docs/figures/qualitative_multi.png" width="880" alt="Qualitative comparison, multiple targets">
</p>

## 4. Using Knob4Seg inside a remote-sensing agent

Knob4Seg is designed to be called as a tool by a planner, not only as a standalone
segmenter. The agent-side design, tool contract and the framework comparison
(Earth-Agent, DeepSeek Harness, AgentScope 1.0, Youtu-Agent, JoyAgent,
Cognitive Kernel-Pro) are in
[docs/agent_stack.md](docs/agent_stack.md). The backup fork is at
[github.com/motong123e-beep/agentscope](https://github.com/motong123e-beep/agentscope)
(`examples/remote_sensing/`).

## 5. Repository layout

```text
.
├── train.py                 # training entry point (CLI, config, loop skeleton)
├── eval.py                  # evaluation entry point (generation + metrics)
├── configs/
│   └── qwen3vl_2b.yaml      # backbone, LoRA, optimisation, data, eval settings
├── knob4seg/
│   ├── config.py            # typed config loader
│   ├── data.py              # JSONL manifest dataset
│   ├── metrics.py           # gIoU / cIoU
│   └── model.py             # model interface (core withheld)
├── data/
│   └── README.md            # manifest format and benchmark statistics
├── NOTICE.md
└── requirements.txt
```

## 6. Data

Training and evaluation use three public benchmarks: **LaSeRS**, **RRSIS-D** and **EarthReason**. This repository does not redistribute images or annotations. See [data/README.md](data/README.md) for the manifest fields and split statistics.

## 7. Quick start

```bash
pip install -r requirements.txt

# 1) inspect the training plan without the core model
python train.py --config configs/qwen3vl_2b.yaml --data-root /path/to/LaSeRS --dry-run

# 2) after the core release
python train.py --config configs/qwen3vl_2b.yaml --data-root /path/to/LaSeRS
python eval.py --config configs/qwen3vl_2b.yaml --ckpt runs/knob4seg_qwen3vl_2b/ckpt_model \
               --data-root /path/to/LaSeRS --split all
```

`train.py --dry-run` validates the manifest, prints the resolved configuration and exits without constructing the model. This is the mode that works today.

## 8. Citation

```bibtex
@article{ouyang2026knob4seg,
  title   = {Coarse--Fine Dual-Branch Visual Token Unmixing for Remote Sensing Reasoning Segmentation},
  author  = {Ouyang, Zhiyu and others},
  year    = {2026},
  note    = {Under review}
}
```

## 9. Contact

Zhiyu Ouyang — Aerospace Information Research Institute, Chinese Academy of Sciences
Email: motong123e@gmail.com

## 10. License

No license is granted at this time. The repository is provided for review and citation purposes only; redistribution or commercial use of the withheld components is not permitted. A permissive license will be added together with the full code release upon acceptance.
