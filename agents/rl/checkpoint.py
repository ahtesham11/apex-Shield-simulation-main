"""Checkpoint helpers: trained actors live in checkpoints/<name>.pt."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch

from agents.rl.networks import Actor

CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"


def checkpoint_path(name: str) -> Path:
    return CHECKPOINT_DIR / f"{name}.pt"


def save_actor(name: str, actor: Actor, meta: Dict) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(name)
    torch.save({"state_dict": actor.state_dict(), "gated": actor.gated, "meta": meta}, path)
    return path


def load_actor(name: str, fixed_beta: float | None = None) -> Actor:
    path = checkpoint_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing trained policy '{path}'. Train it with: python train_rl.py --algo {name}"
        )
    ckpt = torch.load(path, map_location="cpu")
    actor = Actor(gated=ckpt["gated"], fixed_beta=fixed_beta)
    actor.load_state_dict(ckpt["state_dict"])
    actor.eval()
    return actor


def load_meta(name: str) -> Dict:
    return torch.load(checkpoint_path(name), map_location="cpu")["meta"]
