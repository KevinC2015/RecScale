# pyre-unsafe

"""Optimizer factory for the research trainer: AdamW (default) or Muon.

Muon is the official ``torch.optim.Muon`` (PyTorch 2.9 or newer). It updates
2-D hidden weight matrices. Embedding tables, biases and other 1-D parameters
are updated with AdamW instead, as the PyTorch documentation recommends.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

_OPTIMIZERS: Tuple[str, ...] = ("adamw", "muon")


def check_optimizer_available(optimizer: str) -> None:
    """Fails early, before any data or model setup, for an unusable optimizer."""
    if optimizer not in _OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {optimizer}, expected one of {_OPTIMIZERS}")
    if optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            'train_fn.optimizer = "muon" needs torch.optim.Muon (PyTorch 2.9 or '
            f"newer), but torch {torch.__version__} is installed. Upgrade PyTorch "
            'or set train_fn.optimizer = "adamw".'
        )


class CombinedOptimizer:
    """Steps several optimizers as one.

    Exposes only what the training loop uses: zero_grad, step, param_groups,
    state_dict and load_state_dict.
    """

    def __init__(self, optimizers: List[torch.optim.Optimizer]) -> None:
        self.optimizers: List[torch.optim.Optimizer] = optimizers

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        return [group for opt in self.optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def state_dict(self) -> Dict[str, Any]:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        for opt, opt_state in zip(self.optimizers, state_dict["optimizers"]):
            opt.load_state_dict(opt_state)


def is_muon_param(name: str, param: torch.nn.Parameter) -> bool:
    """Muon takes 2-D weight matrices, but not embedding tables."""
    return param.ndim == 2 and "emb" not in name.lower()


def create_optimizer(
    model: torch.nn.Module,
    optimizer: str,
    learning_rate: float,
    weight_decay: float,
    muon_learning_rate: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    betas: Tuple[float, float] = (0.9, 0.98),
):  # pyre-ignore [3]
    """Creates "adamw" (all parameters) or "muon" (torch.optim.Muon plus AdamW).

    Every parameter group gets a "base_lr" entry so learning-rate warmup can
    scale each group from its own base learning rate.
    """
    check_optimizer_available(optimizer)
    if optimizer == "adamw":
        optimizers: List[torch.optim.Optimizer] = [
            torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                betas=betas,
                weight_decay=weight_decay,
            )
        ]
    else:
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        muon_params = [p for n, p in named if is_muon_param(n, p)]
        adamw_params = [p for n, p in named if not is_muon_param(n, p)]
        if not muon_params:
            raise ValueError("optimizer=muon found no 2-D weight matrices to update")
        logging.info(
            f"Muon updates {len(muon_params)} matrices "
            f"({sum(p.numel() for p in muon_params)} parameters); AdamW updates "
            f"{len(adamw_params)} tensors "
            f"({sum(p.numel() for p in adamw_params)} parameters)."
        )
        optimizers = [
            torch.optim.Muon(
                muon_params,
                lr=muon_learning_rate
                if muon_learning_rate is not None
                else learning_rate,
                weight_decay=weight_decay,
                momentum=muon_momentum,
                ns_steps=muon_ns_steps,
                adjust_lr_fn=muon_adjust_lr_fn,
            )
        ]
        if adamw_params:
            optimizers.append(
                torch.optim.AdamW(
                    adamw_params,
                    lr=learning_rate,
                    betas=betas,
                    weight_decay=weight_decay,
                )
            )

    for opt in optimizers:
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return optimizers[0] if len(optimizers) == 1 else CombinedOptimizer(optimizers)
