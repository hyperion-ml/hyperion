"""Check the XVectorP training and fine-tuning CLI contracts."""

from pathlib import Path

import pytest

from hyperion.bin.finetune_xvectorp import make_parser as make_finetune_parser
from hyperion.bin.train_xvectorp import make_parser as make_train_parser
from hyperion.torch.models import ResNetXVectorP

CONF_DIR = Path(__file__).resolve().parents[3] / "egs" / "voxceleb" / "v3.1" / "conf"
DATA_ARGS = [
    "--data.train.dataset.dataset-path",
    "train",
    "--data.val.dataset.dataset-path",
    "val",
]


def test_train_parser_accepts_model_construction() -> None:
    """The training command accepts the Stage 1 architecture configuration."""
    parser = make_train_parser(ResNetXVectorP)
    config = CONF_DIR / "train_fwseresnet34_xvectorp_stage1_v3.1.yaml"
    args = parser.parse_args(["--cfg", str(config), *DATA_ARGS])
    assert args.model.resnet_encoder.resnet_type == "fwseresnet34"
    with pytest.raises(SystemExit):
        parser.parse_args([*DATA_ARGS, "--model.override-head"])


def test_finetune_parser_requires_checkpoint_and_limits_model_options() -> None:
    """The fine-tuning command accepts Stage 2 overrides and requires weights."""
    parser = make_finetune_parser(ResNetXVectorP)
    config = CONF_DIR / "train_fwseresnet34_xvectorp_stage2_v3.1.yaml"
    config_args = ["--cfg", str(config), *DATA_ARGS]
    with pytest.raises(SystemExit):
        parser.parse_args(config_args)

    checkpoint_args = [*config_args, "--in-model-file", "stage1.pth"]
    args = parser.parse_args(checkpoint_args)
    assert args.model.override_head and args.model.head.margin == 0.3
    with pytest.raises(SystemExit):
        parser.parse_args(
            [*checkpoint_args, "--model.resnet_encoder.resnet-type", "resnet34"]
        )
