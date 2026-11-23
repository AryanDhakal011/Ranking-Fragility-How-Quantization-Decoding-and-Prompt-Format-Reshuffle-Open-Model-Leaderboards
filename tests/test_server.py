import pytest

from rankfrag.server import cuda_offloaded_layers


@pytest.mark.parametrize(
    ("placement", "buffer", "expected"),
    [
        ("29/29", "CUDA0 model buffer size = 1252.41 MiB", 29),
        ("29/29", "CUDA1 model buffer size = 1252.41 MiB", 29),
        ("28/29", "CUDA0 model buffer size = 1252.41 MiB", None),
        ("29/29", "CUDA_Host model buffer size = 1252.41 MiB", None),
        ("29/29", "CUDA0 model buffer size = 0.00 MiB", None),
        (None, "CUDA0 model buffer size = 1252.41 MiB", None),
    ],
)
def test_cuda_offload_requires_full_layer_placement_and_device_memory(placement, buffer, expected):
    log = f"load_tensors: {buffer}\n"
    if placement is not None:
        log += f"load_tensors: offloaded {placement} layers to GPU\n"
    assert cuda_offloaded_layers(log) == expected
