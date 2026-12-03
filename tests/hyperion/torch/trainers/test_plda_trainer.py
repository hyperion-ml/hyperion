"""Regression coverage for PLDA binary trial requirements."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hyperion.torch.models.plda.plda_base import PLDABase
from hyperion.torch.trainers.plda_trainer import PLDATrainer


class _ScoringModel(PLDABase):
    def llr_1vs1(
        self, x1: torch.Tensor, x2: torch.Tensor, preproc: bool = True
    ) -> torch.Tensor:
        return (x1 - self.mu) @ (x2 - self.mu).T

    def llr_1vs1_and_self(
        self, x1: torch.Tensor, x2: torch.Tensor, preproc: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.llr_1vs1(x1, x2, preproc=preproc),
            self.llr_1vs1(x1, x1, preproc=preproc),
        )


def _make_trainer(tmp_path: Path, binary_loss_weight: float = 1.0) -> PLDATrainer:
    model = _ScoringModel(
        x_dim=3, x_ref=torch.eye(3), adapt_margin=True, margin_warmup_epochs=0
    )
    return PLDATrainer(
        model=model,
        optim={"opt_type": "sgd", "lr": 0.01},
        train_mode="full",
        binary_loss_weight=binary_loss_weight,
        exp_path=tmp_path,
        device=torch.device("cpu"),
        loggers=[],
    )


def _batch(labels: list[int]) -> dict[str, torch.Tensor]:
    return {
        "x": torch.eye(3)[: len(labels)],
        "class_id": torch.tensor(labels, dtype=torch.long),
    }


@pytest.mark.parametrize("labels", [[], [0], [0, 0, 0], [0, 1, 2]])
@pytest.mark.parametrize("training", [True, False])
def test_binary_loss_rejects_batches_without_both_trial_types(
    tmp_path: Path, labels: list[int], training: bool
) -> None:
    trainer = _make_trainer(tmp_path)
    trainer.model.train(training)
    before_forward = Mock()
    trainer.model.register_forward_pre_hook(before_forward)
    step = trainer.training_step if training else trainer.validation_step

    with pytest.raises(ValueError, match="requires target and non-target trials"):
        step(0, _batch(labels))

    before_forward.assert_not_called()


@pytest.mark.parametrize("training", [True, False])
def test_binary_loss_accepts_mixed_trials(tmp_path: Path, training: bool) -> None:
    trainer = _make_trainer(tmp_path)
    trainer.model.train(training)
    step = trainer.training_step if training else trainer.validation_step
    size, metrics = step(0, _batch([0, 0, 1]))

    assert size == 3
    assert torch.isfinite(torch.tensor(metrics["loss_bin"]))
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    if training:
        assert torch.isfinite(trainer.model.mu.grad).all()


def test_multiclass_only_accepts_a_batch_without_target_trials(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path, binary_loss_weight=0.0)
    _, metrics = trainer.training_step(0, _batch([0, 1, 2]))

    assert "loss_bin" not in metrics
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def _distributed_trial_worker(rank: int, rendezvous: str, tmp_path: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _make_trainer(tmp_path)
        trainer.world_size = dist.get_world_size()
        before_forward = Mock()
        trainer.model.register_forward_pre_hook(before_forward)
        labels = [0, 0, 1] if rank == 0 else [0, 1, 2]

        with pytest.raises(ValueError, match="each batch on every rank"):
            trainer.training_step(0, _batch(labels))

        before_forward.assert_not_called()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_invalid_binary_batch_stops_every_rank(tmp_path: Path) -> None:
    mp.spawn(
        _distributed_trial_worker,
        args=((tmp_path / "rendezvous").as_uri(), tmp_path),
        nprocs=2,
    )
