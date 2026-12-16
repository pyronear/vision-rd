"""Restart a training command after native crashes, resuming from its checkpoint."""

import logging
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

#: A native crash (SIGSEGV) is returncode -11 from subprocess, or 139 via a shell.
CRASH_CODES = frozenset({-11, 139})


def run_with_restarts(
    run: Callable[[bool], int], checkpoint: Path, max_restarts: int
) -> int:
    """Call ``run(resume)`` until it succeeds; retry native crashes only.

    ``run`` receives ``resume=True`` whenever ``checkpoint`` exists. A crash is
    retried at most ``max_restarts`` times, and only if a checkpoint exists to
    resume from; any other failure is returned immediately. Returns a process
    exit code (0 on success, positive otherwise).
    """
    attempt = 0
    while True:
        resume = checkpoint.exists()
        logger.info("Training attempt %d (resume=%s)", attempt + 1, resume)
        rc = run(resume)
        if rc == 0:
            return 0
        if rc not in CRASH_CODES or attempt >= max_restarts or not checkpoint.exists():
            logger.error("Training failed with exit code %d; not retrying", rc)
            return rc if rc > 0 else 1
        attempt += 1
        logger.warning("Crash (exit %d); restart %d/%d", rc, attempt, max_restarts)
