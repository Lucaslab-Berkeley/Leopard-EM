"""run_multiprocess_jobs / run_device_jobs: failures raise; the caller's device survives.

Each call spawns processes that import torch, so the cases are grouped into few calls.
"""

import os

import pytest
import torch

from leopard_em.backend.distributed import run_device_jobs, run_multiprocess_jobs


# Module level so spawned child processes can import it
def _worker(result_dict, rank, behaviour="ok"):
    if behaviour == "raise":
        raise ValueError(f"simulated failure on rank {rank}")
    if behaviour == "exit":
        os._exit(3)  # dies without running exception handlers
    if behaviour == "no_result":
        return
    result_dict[rank] = rank * 10


def test_successful_workers_return_all_results_by_rank():
    results = run_multiprocess_jobs(_worker, [{}, {}, {}], ranks=[0, 4, 7])
    assert results == {0: 0, 4: 40, 7: 70}


def test_failed_workers_raise_with_every_reason():
    kwargs_list = [
        {},  # succeeds
        {"behaviour": "raise"},
        {"behaviour": "exit"},
        {"behaviour": "no_result"},
    ]
    with pytest.raises(RuntimeError) as excinfo:
        run_multiprocess_jobs(_worker, kwargs_list)

    message = str(excinfo.value)
    assert "3 of 4 worker processes failed" in message
    assert "process 0" not in message
    assert "process 1 raised an exception" in message
    assert "ValueError: simulated failure on rank 1" in message  # child traceback
    assert "process 2 exited with code 3" in message
    assert "process 3 exited without storing a result" in message


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2+ CUDA devices to tell the caller's device from the worker's",
)
def test_run_device_jobs_restores_cuda_device_when_worker_raises():
    """The caller's current device is restored even if the in-process job fails."""

    def _sets_device_then_fails(result_dict, rank, device):
        torch.cuda.set_device(device)
        raise RuntimeError("simulated worker failure")

    torch.cuda.set_device(0)
    with pytest.raises(RuntimeError, match="simulated worker failure"):
        run_device_jobs(_sets_device_then_fails, [{"device": torch.device("cuda", 1)}])

    assert torch.cuda.current_device() == 0
