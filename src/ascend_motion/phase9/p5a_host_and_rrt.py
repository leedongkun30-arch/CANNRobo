"""Phase 5A Host & RRT Acceleration:
1. HaltonSequencer dirty-guarded reset (skips 14x copy.deepcopy per query when unused).
2. Zero-alloc RRTSampler.generate_proposals (caches slot_idx & inv_w tensors, exact paired-distance parity).
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def install_p5a_host_and_rrt():
    from curobo._src.util.sampling.sequencer_halton import HaltonSequencer
    from curobo._src.graph_planner.rrt.sampler_rrt import RRTSampler

    orig_init = HaltonSequencer.__init__
    orig_rand = HaltonSequencer.random
    orig_ff = HaltonSequencer.fast_forward
    orig_reset = HaltonSequencer.reset

    def fast_init(self, ndims: int, seed: int = 123, scramble: bool = True):
        orig_init(self, ndims, seed=seed, scramble=scramble)
        self._p5a_dirty = False

    def fast_rand(self, n_samples: int):
        self._p5a_dirty = True
        return orig_rand(self, n_samples)

    def fast_ff(self, steps: int):
        if steps > 0:
            self._p5a_dirty = True
        return orig_ff(self, steps)

    def fast_reset(self) -> None:
        if getattr(self, "_p5a_dirty", True):
            orig_reset(self)
            self._p5a_dirty = False

    orig_gen_props = RRTSampler.generate_proposals

    def fast_gen_props(self, batch_size: int, candidates: int, active=None, passive=None, scale: float = 0.7):
        if batch_size < 1 or candidates < 1 or active is None or passive is None or active.device.type != "npu":
            return orig_gen_props(self, batch_size, candidates, active=active, passive=passive, scale=scale)
        shape = (batch_size, candidates, self.action_dim)
        if active.shape != shape or passive.shape != shape:
            return orig_gen_props(self, batch_size, candidates, active=active, passive=passive, scale=scale)

        uniform = self.generate_action_samples(batch_size * candidates).reshape(shape)
        if self._proposal_output.shape != uniform.shape:
            self._proposal_output = torch.empty_like(uniform)
        self._proposal_output.copy_(uniform)
        guided = 2 * candidates // 3
        if guided > 0:
            buffer = self.action_sample_generator
            k_nb = min(4, candidates)
            sc_cache = getattr(self, "_p5a_slot_cache", None)
            if sc_cache is None:
                sc_cache = {}
                self._p5a_slot_cache = sc_cache
            skey = (guided, k_nb, float(scale), str(uniform.device), str(uniform.dtype))
            cached = sc_cache.get(skey)
            if cached is None:
                slot_idx = (torch.arange(guided, device=uniform.device) % k_nb).contiguous()
                inv_w = (float(scale) / self.distance_weight).to(device=uniform.device, dtype=uniform.dtype)
                cached = (slot_idx, inv_w)
                sc_cache[skey] = cached
            slot_idx, inv_w = cached

            act_b = active.reshape(batch_size, candidates, self.action_dim)
            pas_b = passive.reshape(batch_size, candidates, self.action_dim)
            d2 = ((act_b - pas_b) * self.distance_weight).square().sum(dim=-1)
            top_idx = d2.topk(k_nb, dim=-1, largest=False).indices
            slot_src = top_idx.index_select(1, slot_idx)
            ctr = 0.5 * (act_b + pas_b)
            chosen = ctr.gather(1, slot_src[:, :, None].expand(-1, -1, self.action_dim))
            noise = torch.randn(chosen.shape, device=uniform.device, dtype=uniform.dtype) * inv_w
            vals = torch.clamp(chosen + noise, buffer.low_bounds, buffer.up_bounds)
            self._proposal_output[:, :guided, :].copy_(vals)
        return self._proposal_output

    with (
        patch.object(HaltonSequencer, "__init__", fast_init),
        patch.object(HaltonSequencer, "random", fast_rand),
        patch.object(HaltonSequencer, "fast_forward", fast_ff),
        patch.object(HaltonSequencer, "reset", fast_reset),
        patch.object(RRTSampler, "generate_proposals", fast_gen_props),
    ):
        yield
