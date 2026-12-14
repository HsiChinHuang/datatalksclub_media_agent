"""Keyframe options as a Nebius Job, for lesson 2.3.

The notebook injects this file and a request into the Module 1 worker image
(docker.io/mnrozhkov/santa-worker:v0.1.0). That image already has Sana and its libraries,
with the Module 1 code in /app, so the Job needs no image of its own.

The request is a small JSON file:

    {"kind": "images", "prompts": ["...", "..."], "width": 832, "height": 480, "out": "/data/jobs/<name>"}

/data is your bucket. The Job writes image-0.png ... image-<N-1>.png there, plus metrics.json
with the model load time and the generation time of each image (`load_s`, `latency_s`, as in
Module 1's metrics_batch.json). Sana loads once for all prompts: the start and the load, the
fixed cost F in Module 1, lesson 05, are paid once per Job, not once per image.
2.3 asks for 832x480, the video's shape, so a video model can use the whole keyframe later.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")  # the worker's own code: common.py, models.py


def now() -> str:
    # timezone.utc, not datetime.UTC: runs on the worker image's Python, whatever its version
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)  # shows up in `nebius ai job logs`


def make_images(
    prompts: list[str], out: Path, width: int, height: int
) -> tuple[float, list[float]]:
    """Load Sana once, then make one image per prompt. Returns the load time and each image's time."""
    import torch

    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(width=width, height=height)  # Sana needs multiples of 32

    start = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - start
    log(f"image model loaded in {load_s:.1f} s")

    gen_s = []
    for i, prompt in enumerate(prompts):
        start = time.monotonic()
        # a different seed per image, so two similar prompts still give two different options
        generator = torch.Generator(device="cuda").manual_seed(spec.seed + i)
        image = pipe(prompt=prompt, **spec.params, generator=generator).images[0]
        gen_s.append(time.monotonic() - start)
        image.save(out / f"image-{i}.png")  # a PNG can be written to the bucket mount directly
        log(f"image-{i}.png in {gen_s[-1]:.1f} s")
    return load_s, gen_s


def main(request_path: str) -> None:
    request = json.loads(Path(request_path).read_text())
    if request["kind"] != "images":
        raise ValueError(f"unknown kind: {request['kind']}")
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    log(f"images: {str(request['prompts'])[:80]}")
    load_s, gen_s = make_images(request["prompts"], out, request["width"], request["height"])
    log(f"generated in {sum(gen_s):.1f} s")

    metrics = {
        "kind": request["kind"],
        "started_at": started_at,
        "finished_at": now(),
        "load_s": round(load_s, 1),
        "latency_s": [round(s, 1) for s in gen_s],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"finished: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
