#!/usr/bin/env python
"""Training entry point for Knob4Seg.

Examples
--------
    python train.py --config configs/qwen3vl_2b.yaml --data-root /data/LaSeRS \
        --manifest /data/LaSeRS/train.jsonl --dry-run

    python train.py --config configs/qwen3vl_2b.yaml --data-root /data/LaSeRS \
        --manifest /data/LaSeRS/train.jsonl --output-dir runs/knob4seg_qwen3vl_2b
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from knob4seg.config import Config
from knob4seg.data import ManifestDataset
from knob4seg.model import ModelNotReleasedError, build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Knob4Seg")
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True, help="directory containing images/ and masks/")
    p.add_argument("--manifest", help="JSONL manifest; required unless --dry-run without data")
    p.add_argument("--output-dir", default="runs/knob4seg")
    p.add_argument("--resume", help="checkpoint directory to resume from")
    p.add_argument("--dry-run", action="store_true", help="validate config and data, then exit")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg: Config, args: argparse.Namespace) -> None:
    # Raises ModelNotReleasedError until the core implementation is published.
    model = build_model(cfg, checkpoint=args.resume)

    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    dataset = ManifestDataset(args.manifest, args.data_root)
    loader = DataLoader(
        dataset,
        batch_size=cfg.get("train.batch_size", 8),
        shuffle=True,
        num_workers=cfg.get("train.num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.get("optim.lr", 1e-4),
        betas=tuple(cfg.get("optim.betas", [0.9, 0.95])),
        weight_decay=cfg.get("optim.weight_decay", 0.0),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("model.precision") == "bf16")
    accum = cfg.get("train.grad_accum", 1)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    step = 0
    optimizer.zero_grad(set_to_none=True)
    for _epoch in range(cfg.get("train.epochs", 5)):
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss(batch)
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    cfg.get("optim.grad_clip", 1.0),
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(json.dumps({"step": step, "loss": float(loss.detach())}))

    model.save_pretrained(out / "ckpt_model")


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config)

    if args.seed is not None:
        seed_everything(args.seed)
    else:
        seed_everything(cfg.get("train.seed", 42))

    if args.manifest:
        dataset = ManifestDataset(args.manifest, args.data_root)
        print(json.dumps({"manifest": args.manifest, "samples": len(dataset)}, ensure_ascii=False))
    elif not args.dry_run:
        raise SystemExit("--manifest is required for training")

    if args.dry_run:
        print(json.dumps(cfg.as_dict(), indent=2, ensure_ascii=False))
        print("dry-run: configuration and manifest validated; model not constructed")
        return

    try:
        train(cfg, args)
    except ModelNotReleasedError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
