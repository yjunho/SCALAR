"""Adsorption searches that run side by side.

A single search leaves most of a GPU unused, so several processes share each GPU.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool

import torch
from ase.calculators.calculator import Calculator

from scalar.evaluation.adsorption.relaxation import Configuration, Search
from scalar.utils.parallel import gpu_pool, process_pool

MEMORY_PER_PROCESS = 4e9  # bytes


class SearchPool:
    """Processes that run adsorption searches.

    Args:
        make_calculator: Function that builds the calculator of a process.
        gpus: Indices of the GPUs. The CPU is used when there are none.
        workers: Number of processes per GPU, or in total on the CPU. By default, there
            is one for each 4 GB of memory, but on the CPU not more than one per thread
            that PyTorch uses.
    """

    def __init__(
        self,
        make_calculator: Callable[[], Calculator],
        gpus: Sequence[int],
        workers: int | None = None,
    ) -> None:
        self.make_calculator = make_calculator
        self.gpus = gpus
        self.workers = _default_workers(gpus) if workers is None else workers
        self._start()

    def run(
        self, searches: Sequence[Search]
    ) -> Iterator[tuple[int, list[Configuration]]]:
        """Run searches, the longest ones first.

        Args:
            searches: The searches.

        Yields:
            The index of a search and its relaxed configurations, in the order in which
            the searches end.

        Raises:
            RuntimeError: A process ended or ran out of memory, also when the search
                was repeated.
        """
        waiting = sorted(
            range(len(searches)), key=lambda index: _cost(searches[index]), reverse=True
        )
        for _ in range(2):
            futures = {
                self.executor.submit(_run_search, searches[index]): index
                for index in waiting
            }
            waiting = []
            try:
                for future in as_completed(futures):
                    index = futures.pop(future)
                    try:
                        configurations = future.result()
                    except (BrokenProcessPool, torch.OutOfMemoryError):
                        waiting.append(index)
                    else:
                        yield index, configurations
            finally:
                # There are some left if the caller stops early.
                for future in futures:
                    future.cancel()
            if not waiting:
                return
            self.restart()
        raise RuntimeError(
            f"{len(waiting)} adsorption searches failed twice. Fewer processes per GPU "
            "need less memory."
        )

    def restart(self) -> None:
        """Replace the processes by new ones, which frees all their memory."""
        self.close()
        self._start()

    def close(self) -> None:
        """End the processes."""
        self.executor.shutdown()

    def _start(self) -> None:
        if self.gpus:
            self.executor = gpu_pool(
                self.gpus, self.workers, _start_worker, self.make_calculator
            )
        else:
            self.executor = process_pool(
                self.workers, _start_worker, self.make_calculator
            )


def _default_workers(gpus: Sequence[int]) -> int:
    if gpus:
        memory = min(torch.cuda.get_device_properties(gpu).total_memory for gpu in gpus)
        return max(1, int(memory / MEMORY_PER_PROCESS))
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return max(1, min(torch.get_num_threads(), int(memory / MEMORY_PER_PROCESS)))


def _cost(search: Search) -> int:
    return (search.num_high_symmetry + search.num_random) * len(search.slab)


_calculator: Calculator


def _start_worker(make_calculator: Callable[[], Calculator]) -> None:
    global _calculator
    _calculator = make_calculator()


def _run_search(search: Search) -> list[Configuration]:
    try:
        return search.run(_calculator)
    finally:
        # The other processes on the GPU need the memory.
        torch.cuda.empty_cache()
