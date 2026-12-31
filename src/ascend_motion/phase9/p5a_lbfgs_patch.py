"""Install the measured refinement interval and host-side sampling optimizations."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import os
from typing import Optional


@contextmanager
def install_p5a_lbfgs(
    enable_host_rrt: bool = True,
    trajopt_check_interval: Optional[int] = 10,
):
    env_ci = os.environ.get("AM_P5A_CHECK_INTERVAL", "").strip()
    if env_ci:
        trajopt_check_interval = int(env_ci)
    elif trajopt_check_interval is None:
        trajopt_check_interval = 10

    with ExitStack() as stack:
        orig_cfg_fn = None

        import v2fast_npu_native as v2nn

        if trajopt_check_interval is not None and int(trajopt_check_interval) > 0:
            ci = int(trajopt_check_interval)
            orig_cfg_fn = v2nn.configure_npu_native_trajopt_settings

            def wrapped_cfg(settings, inner_iters=15, check_interval=15, max_iters=60):
                if int(inner_iters) == 15 and int(check_interval) == 15 and int(max_iters) % ci == 0:
                    return orig_cfg_fn(settings, inner_iters=ci, check_interval=ci, max_iters=max_iters)
                return orig_cfg_fn(settings, inner_iters=inner_iters, check_interval=check_interval, max_iters=max_iters)

            v2nn.configure_npu_native_trajopt_settings = wrapped_cfg

        if enable_host_rrt:
            from p5a_host_and_rrt import install_p5a_host_and_rrt
            stack.enter_context(install_p5a_host_and_rrt())

        try:
            yield
        finally:
            if orig_cfg_fn is not None:
                v2nn.configure_npu_native_trajopt_settings = orig_cfg_fn
