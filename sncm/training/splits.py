"""XSum training inputs. Keep held-out test data out of the training loops."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SummarySplits:
    train_sums: torch.Tensor
    val_sums: torch.Tensor
    train_docs: torch.Tensor | None = None
    val_docs: torch.Tensor | None = None

    @classmethod
    def load(cls, path, *, conditional=False, max_train=None):
        data = torch.load(path, map_location="cpu", weights_only=True)
        limit = max_train or None
        return cls(
            train_sums=data["train_sums"][:limit],
            val_sums=data["val_sums"],
            train_docs=data["train_docs"][:limit] if conditional else None,
            val_docs=data["val_docs"] if conditional else None,
        )
