"""S3a (v2-Fast v0.9.0): Drop-in Wave-3b SoA RNEA adapter (native CANN Ascend C or Triton)."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

try:
    from triton_v2_rnea import TritonRnea
except ImportError:
    TritonRnea = None


@contextmanager
def install_s3_rnea_v090():
    from ascend_motion.native_cann import should_use_native_cann

    if should_use_native_cann() or TritonRnea is None:
        from ascend_motion.humanoid_g1.rnea import install_hybrid_ac

        with ExitStack() as stack:
            install_hybrid_ac(stack)
            yield
        return

    import timeopt_pose as stock

    orig_compute = stock.NpuPoseTorque.compute_inverse_dynamics

    def fast_compute(self, js, f_ext=None):
        if f_ext is not None or js.velocity is None or js.acceleration is None:
            return orig_compute(self, js, f_ext)
        self.counts[self.control] = self.counts.get(self.control, 0) + 1
        tri = getattr(self, "_triton_rnea_v090", None)
        if tri is None:
            tri = TritonRnea(self.config.kinematics_config, self.recursion.world_acceleration)
            self._triton_rnea_v090 = tri
        return tri(js.position, js.velocity, js.acceleration, None)

    with ExitStack() as stack:
        stack.enter_context(patch.object(stock.NpuPoseTorque, "compute_inverse_dynamics", fast_compute))
        yield
