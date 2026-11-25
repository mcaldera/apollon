"""W&B helper: online if credentials exist, otherwise offline (sync later with `wandb sync`)."""

from __future__ import annotations

import os

from apollon import paths

PROJECT = "apollon"


def _has_credentials() -> bool:
    """Ask the wandb SDK itself (env var, .netrc for whatever host it's configured for, settings)."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        import wandb

        return bool(wandb.Api().api_key)
    except Exception:
        return False


def init_run(name: str, config: dict, group: str | None = None, job_type: str | None = None):
    import wandb

    mode = os.environ.get("WANDB_MODE") or ("online" if _has_credentials() else "offline")
    return wandb.init(project=PROJECT, name=name, config=config, group=group, job_type=job_type,
                      mode=mode, dir=str(paths.DATA_DIR))
