"""Model interface.

The architecture, the confidence boundary renderer, the coverage field and the
fine-branch losses are part of the unpublished manuscript and are not included
in this preview. The interface below is what the training and evaluation entry
points expect; it will be backed by the real implementation upon acceptance.
"""
from __future__ import annotations

from .config import Config


class ModelNotReleasedError(RuntimeError):
    pass


def build_model(cfg: Config, checkpoint: str | None = None):
    """Construct Knob4Seg.

    Parameters
    ----------
    cfg : Config
        Parsed YAML configuration.
    checkpoint : str, optional
        Path to a trained checkpoint directory.

    Raises
    ------
    ModelNotReleasedError
        Always, until the paper is accepted.
    """
    raise ModelNotReleasedError(
        "Knob4Seg model code is not included in this preview. "
        "It will be released here once the manuscript is accepted. "
        "Use `python train.py --dry-run` to inspect the configuration and data pipeline."
    )
