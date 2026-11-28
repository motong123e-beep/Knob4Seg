#!/usr/bin/env python
"""Evaluation entry point for Knob4Seg.

The model interface used here is:

    masks = model.predict(images, instructions, tau=0.5)

`images` is a list of PIL images, `instructions` a list of strings, and `masks`
a list of binary numpy arrays at the original image resolution.

Example
-------
    python eval.py --config configs/qwen3vl_2b.yaml \
        --ckpt runs/knob4seg_qwen3vl_2b/ckpt_model \
        --data-root /data/LaSeRS --manifest /data/LaSeRS/test_all.jsonl \
        --split all --tau 0.5 --out results/lasers.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from knob4seg.config import Config
from knob4seg.data import ManifestDataset
from knob4seg.metrics import SegmentationMeter
from knob4seg.model import ModelNotReleasedError, build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Knob4Seg")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", default="all", help="subset name; 'all' evaluates every entry")
    p.add_argument("--tau", type=float, default=None, help="boundary threshold (default: config)")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config)
    tau = args.tau if args.tau is not None else cfg.get("renderer.tau", 0.5)

    dataset = ManifestDataset(args.manifest, args.data_root)
    items = [x for x in dataset.items if args.split == "all" or x.get("subset") == args.split]
    if args.max_samples:
        items = items[: args.max_samples]

    try:
        model = build_model(cfg, checkpoint=args.ckpt)
    except ModelNotReleasedError as exc:
        raise SystemExit(str(exc)) from exc

    meter = SegmentationMeter()
    for start in range(0, len(items), 8):
        batch = items[start : start + 8]
        samples = [dataset[i] for i in range(start, min(start + 8, len(items)))]
        preds = model.predict(
            [s["image"] for s in samples],
            [s["instruction"] for s in samples],
            tau=tau,
        )
        for pred, sample in zip(preds, samples):
            # `pred` may be a single mask or a list of masks for multi-target samples
            pred_list = pred if isinstance(pred, (list, tuple)) else [pred]
            meter.add(pred_list, sample["masks"])
        print(json.dumps({"done": min(start + 8, len(items)), "total": len(items)}))

    result = meter.result()
    result.update({"tau": tau, "split": args.split, "manifest": args.manifest})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
