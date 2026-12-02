"""Automagic v3 for accumulated gradients. See NOTICE.md for the source and license."""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


class Automagic3(Optimizer):
    """Adapt one step size per group from magnitude-weighted sign histories."""

    def __init__(self, params, lr=1e-6, min_lr=1e-8, max_lr=1e3, beta2=0.999,
                 eps=1e-30, clip_threshold=1.0, weight_decay=0.0, polarity_history=8):
        super().__init__(params, dict(lr=lr, min_lr=min_lr, max_lr=max_lr, beta2=beta2,
                                      eps=eps, clip_threshold=clip_threshold,
                                      weight_decay=weight_decay, polarity_history=polarity_history))

    def add_param_group(self, param_group):
        settings = {**self.defaults, **param_group}
        if not all(math.isfinite(settings[k]) and settings[k] > 0
                   for k in ("min_lr", "max_lr", "clip_threshold", "eps")):
            raise ValueError("Automagic v3 requires positive finite bounds, eps and clip_threshold")
        lr = settings["lr"]
        if not math.isfinite(lr) or lr < 0 or settings["min_lr"] > settings["max_lr"]:
            raise ValueError("Automagic v3 requires a nonnegative initial LR and min_lr <= max_lr")
        if not 0 <= settings["beta2"] < 1 or not 0 <= settings["weight_decay"] < math.inf:
            raise ValueError("Invalid Automagic v3 beta2 or weight decay")
        history = settings["polarity_history"]
        if type(history) is not int or not 2 <= history <= 64:
            raise ValueError("Automagic v3 polarity_history must be an integer from 2 to 64")
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        for p in group["params"]:
            if p.dtype not in (torch.float32, torch.bfloat16, torch.float16) or p.numel() == 0:
                raise ValueError("Automagic v3 requires nonempty FP32, BF16 or FP16 parameters")
        initial = min(max(lr, group["min_lr"]), group["max_lr"]) if lr else 0
        device = group["params"][0].device if group["params"] else "cpu"
        group["current_lr"] = torch.tensor(initial, dtype=torch.float32, device=device)

    @staticmethod
    def _init_state(p, history):
        state = dict(sign_history=torch.zeros((history, (p.numel() + 7) // 8), dtype=torch.uint8,
                                              device=p.device), hist_idx=0, hist_fill=0)
        if p.ndim >= 2:
            state["exp_avg_sq_row"] = p.new_zeros(p.shape[:-1])
            state["exp_avg_sq_col"] = p.new_zeros((*p.shape[:-2], p.shape[-1]))
        else:
            state["exp_avg_sq"] = torch.zeros_like(p)
        return state

    @staticmethod
    def _update_direction(grad, state, group):
        squared = grad.square()
        beta = group["beta2"]
        eps = group["eps"]
        if grad.ndim >= 2:
            row_state, col_state = state["exp_avg_sq_row"], state["exp_avg_sq_col"]
            row, col = row_state.float(), col_state.float()
            row.mul_(beta).add_(squared.mean(dim=-1).add_(eps), alpha=1 - beta)
            col.mul_(beta).add_(squared.mean(dim=-2).add_(eps), alpha=1 - beta)
            if row_state.dtype != torch.float32:
                row_state.copy_(row)
                col_state.copy_(col)
            row_factor = (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
            update = (row_factor * col.unsqueeze(-2).rsqrt()).mul_(grad)
        else:
            stored = state["exp_avg_sq"]
            moment = stored.float().mul_(beta).add_(squared, alpha=1 - beta)
            if stored.dtype != torch.float32:
                stored.copy_(moment)
            update = moment.add(eps).rsqrt_().mul_(grad)
        limit = group["clip_threshold"]
        rms = update.norm() / math.sqrt(update.numel())
        return update.div_((rms / limit).clamp_(min=1)).clamp_(-limit, limit)

    @staticmethod
    def _vote(update, state, shifts):
        planes = state["sign_history"]
        h, width = planes.shape
        bits = update.flatten().gt(0)
        bits = torch.nn.functional.pad(bits, (0, width * 8 - bits.numel()))
        index = state["hist_idx"]
        planes[index].copy_((bits.view(width, 8).to(torch.uint8) << shifts).sum(1, dtype=torch.uint8))
        state["hist_idx"] = (index + 1) % h
        state["hist_fill"] = min(h, state["hist_fill"] + 1)
        if state["hist_fill"] < h:
            return None
        # Compare adjacent packed signs, including the ring wrap but excluding newest-to-oldest.
        same = torch.full_like(planes[0], 255)
        alternating = same.clone()
        for offset in range(1, h):
            left = (state["hist_idx"] + offset - 1) % h
            flips = planes[left] ^ planes[(left + 1) % h]
            same.bitwise_and_(~flips)
            alternating.bitwise_and_(flips)
        weights = update.abs().flatten()
        up = ((same[:, None] >> shifts) & 1).flatten()[:weights.numel()]
        down = ((alternating[:, None] >> shifts) & 1).flatten()[:weights.numel()]
        return (weights * up).sum().sub_((weights * down).sum()), weights.sum()

    def _rounding_generators(self):
        # DDP ranks have different training RNGs. Identical reduced updates must
        # use identical rounding draws to keep their low-precision replicas equal.
        if not torch.distributed.is_initialized():
            return {}
        devices = {p.device for group in self.param_groups if group["lr"] for p in group["params"]
                   if p.dtype != torch.float32 and p.requires_grad}
        if not devices:
            return {}
        seed = torch.empty((), dtype=torch.int64, device=next(iter(devices))).random_()
        torch.distributed.broadcast(seed, src=0)
        value = seed.item()
        return {device: torch.Generator(device=device).manual_seed(value) for device in devices}

    def _step_parameter(self, p, group, rate, shifts, generator):
        if p.grad.is_sparse:
            raise RuntimeError("Automagic v3 requires dense gradients")
        if not self.state[p]:
            self.state[p] = self._init_state(p, group["polarity_history"])
        state = self.state[p]
        update = self._update_direction(p.grad.detach().float(), state, group)
        vote = self._vote(update, state, shifts)
        data = p.float()
        if group["weight_decay"]:
            update.add_(data, alpha=group["weight_decay"])
        data.addcmul_(update, rate.to(p.device), value=-1)
        if p.dtype != torch.float32:
            drop_bits = 16 if p.dtype == torch.bfloat16 else 13
            raw = data.contiguous().view(torch.int32)
            random_bits = torch.randint(1 << drop_bits, raw.shape, dtype=raw.dtype,
                                        device=raw.device, generator=generator)
            raw.add_(random_bits).bitwise_and_(-(1 << drop_bits))
            p.copy_(raw.view(torch.float32))
        return vote

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        generators = self._rounding_generators()
        shifts = {}
        for group in self.param_groups:
            if group["lr"] == 0:
                continue
            rate = group["current_lr"]
            total = mass = None
            for p in group["params"]:
                if not p.requires_grad or p.grad is None:
                    continue
                if p.device not in shifts:
                    shifts[p.device] = torch.arange(8, dtype=torch.uint8, device=p.device)
                vote = self._step_parameter(p, group, rate, shifts[p.device], generators.get(p.device))
                if vote is not None:
                    num, den = (v.to(rate.device) for v in vote)
                    if total is None:
                        total, mass = num, den
                    else:
                        total.add_(num)
                        mass.add_(den)
            if total is not None:
                factor = total.div_(mass.clamp_(min=1e-30)).clamp_(-1, 1).exp_()
                group["current_lr"] = (rate * factor).clamp_(group["min_lr"], group["max_lr"])
        return loss

    def load_state_dict(self, state_dict):
        for saved in state_dict["param_groups"]:
            if "current_lr" not in saved or "polarity_history" not in saved:
                raise ValueError("Checkpoint does not contain Automagic v3 group state")
        # The generic loader casts all parameter state to the parameter dtype.
        # Keep the bit-packed histories out of that cast and restore them directly.
        moments = {key: {name: value for name, value in state.items() if name != "sign_history"}
                   for key, state in state_dict["state"].items()}
        super().load_state_dict({**state_dict, "state": moments})
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            device = group["params"][0].device if group["params"] else "cpu"
            group["current_lr"] = saved_group["current_lr"].detach().to(device=device, dtype=torch.float32).clone()
            for key, p in zip(saved_group["params"], group["params"], strict=True):
                saved = state_dict["state"].get(key)
                if not saved:
                    continue
                history = saved["sign_history"]
                if history.shape != (group["polarity_history"], (p.numel() + 7) // 8):
                    raise ValueError("Automagic v3 checkpoint sign history shape differs")
                self.state[p]["sign_history"] = history.to(device=p.device, dtype=torch.uint8).clone()
