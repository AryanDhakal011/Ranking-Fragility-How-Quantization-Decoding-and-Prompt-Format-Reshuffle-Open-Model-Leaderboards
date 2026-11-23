import re
import socket
import subprocess
import time
from contextlib import contextmanager

import httpx

LLAMA_COMMIT = "e300919cc704ddde3a8a8346a8714f57eeeee71b"


def cuda_offloaded_layers(log_text):
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    buffers = re.findall(r"\bCUDA\d+\s+model buffer size\s*=\s*([\d.]+) MiB", log_text)
    if (
        not layers
        or any(int(loaded) != int(total) or int(total) == 0 for loaded, total in layers)
        or not any(float(size) > 0 for size in buffers)
    ):
        return None
    return int(layers[-1][0])


class Server:
    def __init__(self, client: httpx.Client):
        self.client = client

    def post(self, route, **payload):
        response = self.client.post(route, json=payload)
        response.raise_for_status()
        return response.json()

    def render(self, prompt, no_think):
        if not prompt.chat:
            return prompt.content
        messages = [{"role": "system", "content": prompt.system}] if prompt.system else []
        messages.append({"role": "user", "content": prompt.content})
        response = self.post("/apply-template", messages=messages)
        rendered = response["prompt"]
        if prompt.system and prompt.system not in rendered:
            merged = [{"role": "user", "content": prompt.system + "\n\n" + prompt.content}]
            rendered = self.post("/apply-template", messages=merged)["prompt"]
        if no_think == "qwen3" and "<think>" not in rendered.rsplit("<|im_start|>assistant", 1)[-1]:
            rendered += "<think>\n\n</think>\n\n"
        return rendered

    def tokens(self, content, *, chat):
        return self.post("/tokenize", content=content, add_special=not chat, parse_special=chat)[
            "tokens"
        ]

    def complete(self, tokens, *, limit, slot, stop=(), grammar=None, seed=20261122):
        params = {
            "prompt": tokens,
            "n_predict": limit,
            "id_slot": slot,
            "stop": list(stop),
            "seed": seed,
            "temperature": 0,
            "cache_prompt": True,
            "return_tokens": True,
        }
        if grammar:
            params["grammar"] = grammar
        return self.post("/completion", **params)


@contextmanager
def engine(executable, gguf, log, *, slots, backend):
    version = subprocess.check_output(
        [str(executable), "--version"], stderr=subprocess.STDOUT, text=True
    )
    match = re.search(r"\bcommit ([a-f\d]{7,40})\)", version)
    if not match or not LLAMA_COMMIT.startswith(match[1]):
        raise RuntimeError(f"llama-server build differs from pinned revision: {version.strip()}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(executable),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        str(slots),
        "-c",
        str(slots * 2048),
        "-ngl",
        "99" if backend == "cuda" else "0",
        "--jinja",
        "--reasoning",
        "off",
        "--no-context-shift",
    ]
    if backend == "cuda":
        cmd.extend(("--log-verbosity", "4"))
    with log.open("ab") as output:
        startup_offset = output.tell()
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        process = subprocess.Popen(cmd, stdout=output, stderr=output, creationflags=flags)
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
            ) as client:
                for _ in range(240):
                    if process.poll() is not None:
                        raise RuntimeError(f"Server exited during startup. See {log}.")
                    try:
                        if client.get("/health", timeout=2).is_success:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"Server startup timed out. See {log}.")
                if backend == "cuda":
                    # The server logger can flush startup messages just after /health is ready.
                    for _ in range(20):
                        with log.open("rb") as stream:
                            stream.seek(startup_offset)
                            startup = stream.read().decode("utf-8", errors="replace")
                        if cuda_offloaded_layers(startup) is not None:
                            break
                        time.sleep(0.1)
                    else:
                        raise RuntimeError(f"Full CUDA weight offload was not verified in {log}.")
                yield Server(client)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
