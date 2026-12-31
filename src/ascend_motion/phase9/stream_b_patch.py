from contextlib import contextmanager
import triton_v2_cuboid as tvc

@contextmanager
def install_stream_b():
    prev = getattr(tvc, "_USE_STREAM_B_CUBOID", False)
    tvc._USE_STREAM_B_CUBOID = True
    try:
        yield
    finally:
        tvc._USE_STREAM_B_CUBOID = prev
