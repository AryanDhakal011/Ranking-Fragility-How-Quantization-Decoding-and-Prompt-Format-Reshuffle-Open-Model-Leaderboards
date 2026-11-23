import json

import httpx
import pytest

from rankfrag.server import Server, cuda_offloaded_layers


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


@pytest.mark.parametrize(
    ("rule", "expected", "stop"),
    [
        ("none", "\n\t\n  A\n\nextra", "limit"),
        ("guarded_blank_line", "\n\t\n  A", "word"),
    ],
)
def test_stream_stop_ignores_leading_whitespace_and_handles_split_delimiter(rule, expected, stop):
    chunks = ["\n", "\t\n  ", "A\n", "\nextra"]
    events = [
        {"content": text, "stop": False, "tokens_predicted": index}
        for index, text in enumerate(chunks, 1)
    ]
    events.append({"content": "", "stop": True, "stop_type": "limit", "tokens_predicted": 4})
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=stream))
    with httpx.Client(base_url="http://test", transport=transport) as client:
        result = Server(client).complete([1], limit=64, slot=0, mc_stop_rule=rule)
    assert result["content"] == expected
    assert result["stop_type"] == stop
