"""
Helpers for distributed training.
"""

import io
import os
import socket

import blobfile as bf

try:
    from mpi4py import MPI
except Exception:
    class _FakeComm:
        def __init__(self): self.rank, self.size = 0, 1
        def bcast(self, x, root=0): return x
        def Get_rank(self): return self.rank
        def Split_type(self, *a, **k): return self
    class _FakeMPI:
        COMM_WORLD = _FakeComm()
        COMM_TYPE_SHARED = 0
    MPI = _FakeMPI()

import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 8

SETUP_RETRY_COUNT = 3


def setup_dist():
    if dist.is_initialized():
        return

    backend = "nccl" if th.cuda.is_available() else "gloo"

    # If not under MPI, behave as single process but still init PG (some code expects it)
    is_single = getattr(MPI.COMM_WORLD, "size", 1) == 1
    if is_single:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        # try env-provided port first; otherwise choose a free one
        port = os.environ.get("MASTER_PORT")
        if not port:
            try:
                port = str(_find_free_port())
            except Exception:
                port = "29500"
            os.environ["MASTER_PORT"] = port
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")

    # retry a few times, choosing a new port on EADDRINUSE
    for attempt in range(SETUP_RETRY_COUNT):
        try:
            dist.init_process_group(backend=backend, init_method="env://")
            return
        except RuntimeError as e:
            msg = str(e)
            if "Address already in use" in msg or "failed to listen" in msg:
                # choose another port and retry
                new_port = str(_find_free_port())
                os.environ["MASTER_PORT"] = new_port
            else:
                raise
    # final try (if loop didn't return)
    dist.init_process_group(backend=backend, init_method="env://")



def dev(device=None):
    """
    Get the device to use for torch.distributed.
    """
    if device is not None:
        return th.device(device)
    
    env_device = os.getenv("DEVICE")
    if env_device:
        return th.device(env_device)
    
    if th.cuda.is_available():
        return th.device(f"cuda:{MPI.COMM_WORLD.Get_rank() % GPUS_PER_NODE}")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file without redundant fetches across MPI ranks.
    """
    if MPI.COMM_WORLD.Get_rank() == 0:
        with bf.BlobFile(path, "rb") as f:
            data = f.read()
    else:
        data = None
    data = MPI.COMM_WORLD.bcast(data)
    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
