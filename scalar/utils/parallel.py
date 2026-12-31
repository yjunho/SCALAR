"""Pools of processes."""

from __future__ import annotations

import os
import signal
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from multiprocessing.queues import SimpleQueue

import torch


def gpu_indices(setting: int | Sequence[int] | None) -> list[int]:
    """Read the setting `gpus` of a command.

    Args:
        setting: Index of a GPU or several ones. None stands for all GPUs.

    Returns:
        Indices of the GPUs.
    """
    if setting is None:
        return list(range(torch.cuda.device_count()))
    return [setting] if isinstance(setting, int) else list(setting)


def process_pool(
    workers: int, initializer: Callable[..., None] | None = None, *arguments: object
) -> ProcessPoolExecutor:
    """Prepare processes that run functions side by side.

    Args:
        workers: Number of processes. Each one uses a single thread.
        initializer: Function that each process calls first.
        *arguments: Arguments of the initializer.

    Returns:
        The pool, whose processes start with the first tasks.
    """
    # New processes inherit the variables. The second one turns off the messages that
    # spglib prints about its internal steps.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["SPGLIB_WARNING"] = "OFF"
    return ProcessPoolExecutor(
        workers, get_context("spawn"), _start, (initializer, *arguments)
    )


def gpu_pool(
    gpus: Sequence[int],
    workers_per_gpu: int,
    initializer: Callable[..., None],
    *arguments: object,
) -> ProcessPoolExecutor:
    """Prepare processes that run functions on several GPUs.

    Args:
        gpus: Indices of the GPUs.
        workers_per_gpu: Number of processes per GPU.
        initializer: Function that each process calls after it has got its GPU.
        *arguments: Arguments of the initializer.

    Returns:
        The pool. The device "cuda" of a process is its own GPU.
    """
    queue = get_context("spawn").SimpleQueue()
    for gpu in [*gpus] * workers_per_gpu:
        queue.put(gpu)
    workers = len(gpus) * workers_per_gpu
    return process_pool(workers, _start_on_gpu, queue, initializer, *arguments)


def _start(initializer: Callable[..., None] | None, *arguments: object) -> None:
    # Ctrl+C then ends the process and not only its current task.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if initializer is not None:
        initializer(*arguments)


def _start_on_gpu(
    queue: SimpleQueue, initializer: Callable[..., None], *arguments: object
) -> None:
    torch.cuda.set_device(queue.get())
    initializer(*arguments)
