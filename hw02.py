import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import dotenv
import nebius_serverless as ns
from pydantic import BaseModel, model_validator
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext
from pydantic_ai.messages import FunctionToolCallEvent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from gpu_utils import delete_unfinished_jobs, s3

# ========== 1. 環境設定 ==========
dotenv.load_dotenv()

WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
BUCKET = os.environ["BUCKET"]
KEYFRAME_SIZE = (832, 480)
MAX_OPTIONS = 4
MAX_BATCHES = 2
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}

def token_factory_model(model_name: str):
    return OpenAIChatModel(
        model_name=model_name,
        provider=OpenAIProvider(
            base_url="https://api.tokenfactory.nebius.com/v1/",
            api_key=os.environ["NEBIUS_API_KEY"],
        ),
    )

# 使用最便宜的視覺模型
MODEL_NAME = "zai-org/GLM-5.3-Flash"
agent_model = token_factory_model(MODEL_NAME)

# ========== 2. 資料結構 ==========
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self

@dataclass
class Card:
    max_options: int = MAX_OPTIONS
    max_batches: int = MAX_BATCHES
    batches: dict[tuple, list[str]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)
    final_image: str | None = None
    jobs: list = field(default_factory=list)

    def options(self) -> list[str]:
        return [name for batch in self.batches.values() for name in batch]

# ========== 3. Judge Agent 設定 ==========
BRIEF = """
Idea: A specific Torbie cat resting in a sunlit room.

Must show: 
- A Torbie cat (must clearly show black/brown tabby stripes, bright orange patches, AND white chin/chest).
- A fluffy tail with dark rings.
- A yellow grid-tiled wall in the background.
- A wooden floor or beige mat.
- Strong warm sunlight or window shadows.

Must not show: 
- People or human hands.
- Readable text or logos.
- Other animals.
- Distorted cat anatomy.
"""

JUDGE_INSTRUCTIONS = f"""
You are an image judge for a pet advertisement. Compare the image with the brief:

{BRIEF}

PASS only if the cat matches ALL the fur descriptions (stripes + orange patches + white), the yellow tiled wall is visible, sunlight is present, and nothing from "Must not show" is in the image. 
Otherwise, return RETRY, list the specific problems, and provide a fix for the prompt.
"""

judge_agent = Agent(
    model=agent_model,
    name="judge_agent",
    output_type=Review,
    instructions=JUDGE_INSTRUCTIONS,
)

# ========== 4. GPU 工具與 Gate 工具 ==========
def preempted(job) -> bool:
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"

def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str]:
    """Generate one image per prompt as keyframe options using a Serverless Job."""
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    
    key = tuple(prompts)
    if key in card.batches:
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Finalize an image that got PASS, or tell the user none did."

    name = f"images-{datetime.now():%Y%m%d-%H%M%S}"
    local = Path("out/jobs") / name
    local.mkdir(parents=True, exist_ok=True)
    request = local / "request.json"
    width, height = KEYFRAME_SIZE
    request.write_text(json.dumps({
        "kind": "images",
        "prompts": prompts,
        "width": width,
        "height": height,
        "out": f"/data/jobs/{name}",
    }))

    print(f"\n[Job] Starting Serverless Job for {len(prompts)} images (this takes a few minutes)...")
    
    for attempt in (1, 2):
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{BUCKET}:/data"],
            inject_files=[
                f"{Path.cwd() / 'job_gen.py'}:/job/job_gen.py",
                f"{request.resolve()}:/job/request.json",
            ],
        ).create()
        card.jobs.append(job)
        print(f"[Job] Created {job.id}. Waiting for completion...")
        job.wait()
        if not preempted(job):
            break
        print(f"[Job] Preempted: creating it once more")

    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")

    files = [f"image-{i}.png" for i in range(len(prompts))]
    for f in [*files, "metrics.json"]:
        s3("cp", f"s3://{BUCKET}/jobs/{name}/{f}", str(local / f))
    
    paths = [str(local / f) for f in files]
    card.batches[key] = paths
    return paths

async def review_image(ctx: RunContext[Card], image_path: str) -> Review:
    """Check a keyframe option against the brief before using it."""
    card = ctx.deps
    if image_path not in card.options():
        raise ModelRetry("Pass one of the file paths generated by generate_keyframe_options.")
    if image_path not in card.reviews:
        print(f"[Judge] Reviewing {Path(image_path).name}...")
        img_content = BinaryContent(data=Path(image_path).read_bytes(), media_type="image/png")
        result = await judge_agent.run(["Review this image.", img_content], usage=ctx.usage)
        card.reviews[image_path] = result.output
        print(f"[Judge] Verdict: {result.output.verdict}")
    return card.reviews[image_path]

def finalize_image(ctx: RunContext[Card], image_path: str) -> str:
    """Finalize the best image after it passes the judge."""
    card = ctx.deps
    if card.final_image is not None:
        return f"Already finalized: {card.final_image}"
    if image_path not in card.options():
        raise ModelRetry(f"{image_path} isn't one of this card's keyframe options.")
    review = card.reviews.get(image_path)
    if review is None:
        raise ModelRetry(f"{image_path} hasn't been reviewed. Check it with review_image first.")
    if review.verdict != "PASS":
        raise ModelRetry(f"{image_path} got RETRY: {'; '.join(review.problems)}. Fix: {review.fix}")
    card.final_image = image_path
    return f"Successfully finalized image: {image_path}"

# ========== 5. Agent 設定 ==========
INSTRUCTIONS = """
You are a media agent creating a cozy pet advertisement. 
Your goal is to generate an image of a specific Torbie cat (calico-tabby mix) in a sunlit room.

Follow these steps:
1. Write 3 different detailed prompts based on the idea. You MUST include the exact fur details: black/brown tabby stripes, orange patches, white chin/chest/paws, and a fluffy ringed tail. Also include the yellow grid-tiled wall and strong sunlight.
2. Call `generate_keyframe_options` with your 3 prompts.
3. Check every generated image using the `review_image` tool.
4. If an image gets a "PASS", call `finalize_image` with that image path and stop.
5. If all images get a "RETRY", read the judge's `fix` suggestions, adjust your prompts, and call `generate_keyframe_options` once more. Do not exceed 2 batches.
6. Tell the user the final image path and why it passed.
"""

media_agent = Agent(
    model=agent_model,
    name="media_agent",
    deps_type=Card,
    tools=[generate_keyframe_options, review_image, finalize_image],
    instructions=INSTRUCTIONS,
)

class NamedCallback:
    def __init__(self, agent):
        self.agent_name = agent.name

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return
        if isinstance(event, FunctionToolCallEvent):
            print(f"TOOL CALL ({self.agent_name}): {event.part.tool_name}({event.part.args})")

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)

# ========== 6. 主程式 ==========
async def main():
    card = Card()
    idea = "A specific Torbie cat resting in a sunlit room with yellow grid tiles and strong window shadows."
    
    print("Starting Agent execution...")
    try:
        result = await media_agent.run(
            idea,
            deps=card,
            event_stream_handler=NamedCallback(media_agent)
        )
        print("\n=== FINAL OUTPUT ===")
        print(result.output)
    finally:
        if card.jobs:
            print("\nCleaning up unfinished jobs...")
            delete_unfinished_jobs([j.id for j in card.jobs])

if __name__ == "__main__":
    asyncio.run(main())
