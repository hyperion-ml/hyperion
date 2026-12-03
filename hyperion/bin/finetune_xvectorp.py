#!/usr/bin/env python
"""Fine-tune an XVectorP checkpoint on waveform data."""

import logging
from typing import Any, Type

from jsonargparse import ArgumentParser

from hyperion.bin.train_xvectorp import make_common_parser, run_cli
from hyperion.torch.hyper_torch_model import HyperTorchModel
from hyperion.torch.models import XVectorP
from hyperion.torch.narchs import HydraHeadType


def init_xvectorp(
    num_classes: int, rank: int, xvecp_class: Type[XVectorP], **kwargs: Any
) -> XVectorP:
    """Load checkpoint weights and apply the architecture's fine-tuning overrides.

    Args:
        num_classes: Number of classes in the training dataset.
        rank: Distributed process rank.
        xvecp_class: Expected architecture of the checkpoint.
        **kwargs: Parsed checkpoint path and model overrides.

    Returns:
        Model ready for fine-tuning.
    """
    checkpoint = kwargs["in_model_file"]
    model = HyperTorchModel.auto_load(checkpoint)
    if not isinstance(model, xvecp_class):
        raise TypeError(f"Expected {xvecp_class.__name__} in {checkpoint}")

    overrides = xvecp_class.filter_finetune_args(**kwargs["model"])
    head = overrides.get("head")
    if overrides.get("override_head") and head is not None:
        if head.get("head_type") == HydraHeadType.CLASSIF:
            overrides["head"] = {**head, "num_classes": num_classes}
    model.change_config(**overrides)
    if model.head is None:
        raise ValueError(
            "XVectorP fine-tuning requires a classification or regression head"
        )
    if rank == 0:
        logging.info(
            "Loaded %s for fine-tuning with model overrides %s", checkpoint, overrides
        )
    return model


def make_parser(xvecp_class: Type[XVectorP]) -> ArgumentParser:
    """Create fine-tuning options for one XVectorP architecture.

    Args:
        xvecp_class: Model class whose fine-tuning overrides should be exposed.

    Returns:
        Parser for the architecture subcommand.
    """
    parser = make_common_parser()
    xvecp_class.add_finetune_args(parser, prefix="model")
    parser.add_argument(
        "--in-model-file",
        type=str,
        required=True,
        help="Input XVectorP model checkpoint used to initialize fine-tuning.",
    )
    return parser


def main() -> None:
    """Parse CLI arguments and launch XVectorP fine-tuning."""
    run_cli("Fine-tune an XVectorP model from audio files", make_parser, init_xvectorp)


if __name__ == "__main__":
    main()
