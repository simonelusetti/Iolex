"""Single Hydra entrypoint for all training, preservation, and figure stages.

Usage:
    python run.py stage=train_selector data.dataset=stsb encoder.family=sbert runtime.seed=0
    python run.py stage=train_tagger tagger.dataset=conll2003 encoder.family=sbert runtime.seed=0
    python run.py stage=preservation eval.task=sbert
    python run.py stage=transfer
    python run.py stage=figures
"""
from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig


def _configure_runtime(cfg: DictConfig) -> None:
    if cfg.runtime.threads:
        torch.set_num_threads(int(cfg.runtime.threads))
    tf32 = bool(cfg.runtime.tf32)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    if str(cfg.runtime.device).startswith("cuda") and not torch.cuda.is_available():
        cfg.runtime.device = "cpu"


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    _configure_runtime(cfg)
    stage = str(cfg.stage)

    if stage == "train_selector":
        from src.train import train_selector
        train_selector(cfg)
    elif stage == "train_tagger":
        from src.tagger import train_tagger
        train_tagger(cfg)
    elif stage == "preservation":
        from src.evaluate import eval_preservation
        eval_preservation(cfg)
    elif stage == "transfer":
        from src.evaluate import eval_transfer
        eval_transfer(cfg)
    elif stage == "figures":
        from src.figures import generate_figures
        generate_figures(cfg)
    else:
        raise ValueError(f"Unknown stage: {stage!r}")


if __name__ == "__main__":
    main()
