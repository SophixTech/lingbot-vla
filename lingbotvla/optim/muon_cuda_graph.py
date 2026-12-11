"""Optional CUDA graph for fixed-layout FSDP Muon updates."""
import logging
import os

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


class MuonCUDAGraph:
    def __init__(self):
        self.graph = None
        self.steps = 0
        self.disabled = False
        self.layout_group = None
        self.layout_flag = None

    def close(self):
        """Release captured NCCL work before destroying its process group."""
        if self.graph is not None:
            torch.cuda.synchronize()
            self.graph.reset()
            self.graph = None
            self.inputs = []
            self.layout = None
            self.disabled = True
        if self.layout_group is not None:
            if dist.is_initialized():
                dist.destroy_process_group(self.layout_group)
            self.layout_group = self.layout_flag = None

    @staticmethod
    def _snapshot(optimizer):
        layout = []
        gradients = []
        for group in optimizer.param_groups:
            layout.append(tuple(group[key] for key in ("lr", "momentum", "weight_decay",
                                "nesterov", "ns_coefficients", "ns_steps", "eps", "adjust_lr_fn")))
            for p in group["params"]:
                g = p.grad
                buf = optimizer.state.get(p, {}).get("momentum_buffer")
                # FSDP sharded parameters and momentum buffers must retain the
                # storage referenced by the recorded kernels. Gradients may move.
                layout.append((id(p), local(p).data_ptr(), local(buf).data_ptr() if buf is not None else None,
                               (g.dtype, tuple(local(g).shape)) if g is not None else None))
                if g is not None:
                    gradients.append(local(g))
        return layout, gradients

    def step(self, optimizer, update):
        self.steps += 1
        if self.disabled or self.steps <= 2:
            update()
            return
        layout, grads = self._snapshot(optimizer)
        if self.graph is None:
            if not grads or not dist.is_initialized() or dist.get_backend() != "nccl":
                raise ValueError("Muon CUDA graph requires CUDA gradients and a single NCCL training group")
            self.layout = layout
            self.inputs = grads
            if os.environ.get("LINGBOT_MUON_HOST_LAYOUT_CHECK") == "1":
                self.layout_group = dist.new_group(backend="gloo")
                self.layout_flag = torch.empty((), dtype=torch.int32, device="cpu")
                if dist.get_rank() == 0:
                    logging.getLogger(__name__).info("Muon layout validation uses CPU Gloo across %d ranks", dist.get_world_size(self.layout_group))
            self.graph = torch.cuda.CUDAGraph()
            # CPU data loading can allocate pinned host buffers on its own
            # thread while Muon captures. Only the training thread accesses
            # this graph's inputs, stream and process group.
            with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                update()
            self.graph.replay()
            if dist.get_rank() == 0:
                logging.getLogger(__name__).info("Muon CUDA graph captured %d gradient buffers", len(grads))
            return

        if self.layout_group is not None:
            # Agreement concerns CPU metadata. Gradient dependencies still follow the
            # current CUDA stream when we copy inputs and replay the update below.
            invalid = self.layout_flag.fill_(int(layout != self.layout))
        else:
            device = grads[0].device if grads else self.inputs[0].device
            invalid = torch.tensor(int(layout != self.layout), device=device)
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=self.layout_group)
        if invalid.item():
            # All ranks take the same path when the schedule or layout changes.
            self.close()
            if dist.get_rank() == 0:
                logging.getLogger(__name__).info("Muon CUDA graph left after schedule or layout change")
            update()
            return
        torch._foreach_copy_(self.inputs, grads)
        self.graph.replay()
        if self.steps == 4 and dist.get_rank() == 0:
            logging.getLogger(__name__).info("Muon CUDA graph replayed with current gradients")
