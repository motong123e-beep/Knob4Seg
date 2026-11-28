# Notice on the preview release

This repository is a **code release preview** for a manuscript currently under
review. To protect unpublished work, the following components are deliberately
withheld and are *not* present in this repository:

- the confidence boundary renderer (CBR) and the token-level coverage field;
- the fine-branch residual head, the anchor construction and the blending rule;
- the coarse–fine losses and the training-time rendering path;
- the Qwen3-VL integration layer and the [SEG]-token wiring;
- dataset preprocessing, tokenisation and collate functions used in training;
- trained weights.

What is included:

- training and evaluation entry points (`train.py`, `eval.py`);
- the YAML configuration used for Qwen3-VL-2B on LaSeRS;
- the JSONL manifest format and benchmark statistics;
- gIoU / cIoU under the official multi-target protocol.

The withheld components will be added to this repository after the manuscript is
accepted. Until then, `knob4seg.model.build_model` raises
`ModelNotReleasedError`; `python train.py --dry-run` can still be used to inspect
the configuration and validate a manifest.

If you need to evaluate a trained checkpoint before the release, please contact
the author.
