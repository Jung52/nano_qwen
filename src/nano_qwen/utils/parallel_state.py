"""Tensor- and expert-parallel process-group metadata."""

from __future__ import annotations

from dataclasses import dataclass

import torch.distributed as dist
from torch import Tensor


@dataclass(frozen=True)
class ParallelGroups:
    tensor_group: dist.ProcessGroup | None
    tensor_rank: int
    tensor_size: int
    tensor_global_ranks: tuple[int, ...]
    expert_group: dist.ProcessGroup | None
    expert_rank: int
    expert_size: int
    expert_global_ranks: tuple[int, ...]


_groups: ParallelGroups | None = None


def initialize_parallel_groups(tensor_size: int, expert_size: int) -> None:
    """Create TP and EP subgroups on every rank in the default group."""
    global _groups
    if _groups is not None:
        raise RuntimeError("Parallel groups are already initialized")
    if not dist.is_initialized():
        raise RuntimeError("The default process group must be initialized first")
    if tensor_size < 1 or expert_size < 1:
        raise ValueError("Parallel group sizes must be positive")

    world_size = dist.get_world_size()
    expected_world_size = tensor_size * expert_size
    if world_size != expected_world_size:
        raise ValueError(
            f"Distributed world size {world_size} does not match "
            f"tensor_parallel_size * expert_parallel_size ({expected_world_size})"
        )

    global_rank = dist.get_rank()
    tensor_rank = global_rank % tensor_size
    expert_rank = global_rank // tensor_size
    tensor_global_ranks = tuple(
        expert_rank * tensor_size + rank for rank in range(tensor_size)
    )
    expert_global_ranks = tuple(
        rank * tensor_size + tensor_rank for rank in range(expert_size)
    )

    tensor_group = None
    expert_group = None

    # All ranks create groups in the same order. Size-one axes need no
    # collective group because their parallel operations are no-ops.
    for current_expert_rank in range(expert_size):
        ranks = tuple(
            current_expert_rank * tensor_size + rank
            for rank in range(tensor_size)
        )
        group = dist.new_group(list(ranks)) if tensor_size > 1 else None
        if global_rank in ranks:
            tensor_group = group

    for current_tensor_rank in range(tensor_size):
        ranks = tuple(
            rank * tensor_size + current_tensor_rank
            for rank in range(expert_size)
        )
        group = dist.new_group(list(ranks)) if expert_size > 1 else None
        if global_rank in ranks:
            expert_group = group

    _groups = ParallelGroups(
        tensor_group=tensor_group,
        tensor_rank=tensor_rank,
        tensor_size=tensor_size,
        tensor_global_ranks=tensor_global_ranks,
        expert_group=expert_group,
        expert_rank=expert_rank,
        expert_size=expert_size,
        expert_global_ranks=expert_global_ranks,
    )


def clear_parallel_groups() -> None:
    global _groups
    _groups = None


def get_tensor_parallel_rank() -> int:
    if _groups is not None:
        return _groups.tensor_rank
    return dist.get_rank()


def get_tensor_parallel_size() -> int:
    if _groups is not None:
        return _groups.tensor_size
    return dist.get_world_size()


def get_tensor_parallel_group() -> dist.ProcessGroup | None:
    return None if _groups is None else _groups.tensor_group


def get_tensor_parallel_global_rank(rank: int) -> int:
    if _groups is None:
        return rank
    if not 0 <= rank < _groups.tensor_size:
        raise ValueError(f"Tensor-parallel rank out of range: {rank}")
    return _groups.tensor_global_ranks[rank]


def get_expert_parallel_rank() -> int:
    return 0 if _groups is None else _groups.expert_rank


def get_expert_parallel_size() -> int:
    return 1 if _groups is None else _groups.expert_size


def get_expert_parallel_group() -> dist.ProcessGroup | None:
    return None if _groups is None else _groups.expert_group


def get_expert_parallel_global_ranks() -> tuple[int, ...]:
    if _groups is None:
        return (dist.get_rank(),)
    return _groups.expert_global_ranks


def all_reduce_tensor_parallel(tensor: Tensor) -> Tensor:
    if get_tensor_parallel_size() > 1:
        dist.all_reduce(tensor, group=get_tensor_parallel_group())
    return tensor


def all_reduce_expert_parallel(tensor: Tensor) -> Tensor:
    if get_expert_parallel_size() > 1:
        dist.all_reduce(tensor, group=get_expert_parallel_group())
    return tensor
