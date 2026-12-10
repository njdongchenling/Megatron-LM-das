# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import torch


def maybe_move_tensor_to_cpu(
    tensor: torch.Tensor,
    as_numpy: bool = False,
    record_stream: bool = False,
    pinned: bool = False,
) -> torch.Tensor:
    """Move a tensor to CPU if it is on GPU.
    Args:
        tensor (torch.Tensor): The tensor to move to CPU.
        as_numpy (bool, optional): Whether to convert the tensor to a numpy array.
                                   Defaults to False.
        record_stream (bool, optional): Whether to record the stream of the tensor, to prevent
                                        memory leak when the DtoH data transfer is on a side
                                        stream. Defaults to False.
        pinned (bool, optional): Stage the copy through a pinned host buffer so that the D2H
                                 transfer becomes a truly asynchronous DMA copy. A pageable
                                 D2H (`tensor.to("cpu", non_blocking=True)`) is still
                                 synchronous on ROCm/HIP: it blocks the host thread until the
                                 copy completes, which stalls the MoE layer in the middle of
                                 the critical path. Defaults to False.

    Returns:
        torch.Tensor: The tensor moved to CPU.
    """
    if torch.is_tensor(tensor) and tensor.is_cuda:
        if pinned:
            cpu_tensor = torch.empty(
                tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
            )
            cpu_tensor.copy_(tensor, non_blocking=True)
        else:
            cpu_tensor = tensor.to(torch.device("cpu"), non_blocking=True)
        if as_numpy:
            cpu_tensor = cpu_tensor.numpy()
        if record_stream:
            tensor.record_stream(torch.cuda.current_stream())
        tensor = cpu_tensor
    return tensor
