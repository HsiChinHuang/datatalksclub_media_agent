"""Lesson 2.3: find and delete leftover Endpoints and Jobs, copy files from your bucket, and
record what each GPU use cost.

It calls the `nebius` CLI from Module 1, so it uses your CLI profile, and the AWS CLI for the
bucket, also set up in Module 1. Every GPU use is added to `costs`; print_costs shows them.
"""

import json
import os
import subprocess
import time

S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}  # a Job in one of these states won't change


def nebius(*args: str) -> dict:
    """Run a nebius CLI command and return its JSON output."""
    result = subprocess.run(["nebius", *args, "--format", "json"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:  # with --async, some commands print an operation ID, not JSON
        return {"output": result.stdout.strip()}


def s3(*args: str) -> None:
    """Run an `aws s3` command against Nebius Object Storage."""
    subprocess.run(
        ["aws", "s3", *args, "--endpoint-url", S3_ENDPOINT],
        check=True,
        capture_output=True,
        text=True,
    )


# --- Costs: rate x seconds, as in Module 1, lesson 05 ---------------------------------------

costs = []


def add_cost(item: str, seconds: float, usd_per_hour: float, gen_s: float | None = None) -> None:
    """Record one GPU use. gen_s is the generation part; the rest is startup and model load."""
    costs.append(
        {
            "item": item,
            "seconds": seconds,
            "gen_s": gen_s,
            "usd": seconds * usd_per_hour / 3600,
        }
    )


def print_costs() -> None:
    """One line per GPU use: how long it ran, how that splits, and what it cost.

    start + load is the VM start, the image pull and the model load: paid once per GPU start
    (the fixed cost F in Module 1, lesson 05). generation is the time spent making images
    (the variable cost c per image). An Endpoint only knows its total, so its split is "-".
    """
    w = max([22] + [len(c["item"]) for c in costs])
    print(
        f"{'GPU use':<{w}}  {'running, s':>10}  {'start + load, s':>15}  {'generation, s':>13}  {'USD':>7}"
    )
    for c in costs:
        if c["gen_s"] is None:
            start_load, gen = "-", "-"
        else:
            start_load, gen = f"{c['seconds'] - c['gen_s']:.0f}", f"{c['gen_s']:.0f}"
        print(
            f"{c['item']:<{w}}  {c['seconds']:>10.0f}  {start_load:>15}  {gen:>13}  {c['usd']:>7.3f}"
        )
    print(f"{'total':<{w}}  {'':>10}  {'':>15}  {'':>13}  {sum(c['usd'] for c in costs):>7.3f}")
    print()
    print("start + load: VM start, image pull and model load, paid once per GPU start.")
    print("generation: making the images. An Endpoint only knows its total time.")
    print("USD is an estimate: GPU time x the price you set, GPU only. A Job that didn't complete")
    print("isn't in this table, but it was billed for the time it ran.")


def refused(name: str, action: str, error: RuntimeError) -> None:
    """Print why Nebius refused a request. The caller asks again on its next check."""
    if "conflict" in str(error).lower():  # Nebius runs one operation at a time on a resource
        print(f"{name}: another operation is still running on it, asking to {action} again later")
    else:
        print(f"{name}: {action} refused, asking again later: {error}")


# --- Endpoints: find and delete the ones the agent left ------------------------------------
# The notebook creates, starts, stops and deletes Endpoints with nebius-serverless (`ns.Endpoint`).
# The library can't list Endpoints, so finding leftovers by name stays here, with the CLI.

NAME_PREFIX = "agent-"  # every Endpoint the agent creates is named agent-<model>-<time>


def agent_endpoint_states() -> list[tuple[str, str, str]]:
    """(ID, name, state) of every agent-... Endpoint, whether this kernel knows about it or not."""
    found = nebius("ai", "endpoint", "list").get("items", [])
    return [
        (e["metadata"]["id"], e["metadata"]["name"], e.get("status", {}).get("state", "?"))
        for e in found
        if e["metadata"]["name"].startswith(NAME_PREFIX)
    ]


def agent_endpoints() -> list[tuple[str, str]]:
    """(ID, name) of every Endpoint created here, whether this kernel still knows about it or not."""
    return [(endpoint_id, name) for endpoint_id, name, _ in agent_endpoint_states()]


def delete_agent_endpoints(timeout_s: int = 600, every_s: int = 15) -> None:
    """Delete every agent-... Endpoint and wait until none is left. Never raises.

    delete() returns as soon as Nebius accepts the request, and the Endpoint stays in the list
    as DELETING until the delete ends. An Endpoint that is already DELETING, for example after
    delete_endpoints(), isn't asked again: Nebius runs one operation at a time on an Endpoint
    and would refuse a second one. A refused request is printed and sent again on the next check.
    After timeout_s, it prints what's still there: run it again then.
    """
    deadline = time.monotonic() + timeout_s
    asked = set()  # Endpoints whose delete Nebius accepted
    last = None
    while True:
        try:
            left = agent_endpoint_states()
        except RuntimeError as e:
            print(f"couldn't list the Endpoints, checking again: {e}")
            left = last
        if left == []:
            print("no agent-... Endpoint left")
            return
        for endpoint_id, name, state in left or []:
            if state == "DELETING" or endpoint_id in asked:
                continue
            try:
                nebius("ai", "endpoint", "delete", "--id", endpoint_id, "--async")
                asked.add(endpoint_id)
                print(f"deleting {name}")
            except RuntimeError as e:
                refused(name, "delete", e)
        states = ", ".join(f"{name} {state}" for _, name, state in left or [])
        if time.monotonic() > deadline:
            print(f"still there after {timeout_s} s: {states}. Run this again in a few minutes")
            return
        if left != last:
            print(f"waiting: {states}")
        last = left
        time.sleep(every_s)


# --- Jobs: delete the ones that haven't ended -----------------------------------------------


def job_state(job_id: str) -> str:
    """The Job's state now, or DELETED once Nebius doesn't know it any more."""
    try:
        return nebius("ai", "job", "get", "--id", job_id)["status"]["state"]
    except RuntimeError as e:
        if "NotFound" in str(e):
            return "DELETED"
        raise


def delete_unfinished_jobs(job_ids, timeout_s: int = 600, every_s: int = 15) -> list[str]:
    """Delete every Job in job_ids that hasn't ended, and wait until they're gone. Never raises.

    A Job that has ended, COMPLETED, FAILED, ERROR or CANCELLED, stays: it doesn't bill, and its
    logs are still there. A Job that hasn't ended is cancelled first and deleted once it has
    ended: Nebius runs one operation at a time on a Job, so a Job that is CANCELLING is only
    waited for. A refused request is printed and sent again on the next check.
    After timeout_s, it prints what's still there: run it again then. Returns the deleted ids.
    """
    left = {}
    for job_id in job_ids:
        try:
            state = job_state(job_id)
        except RuntimeError as e:
            print(f"{job_id}: couldn't get its state, deleting it anyway: {e}")
            state = "?"
        if state not in FINAL | {"DELETED"}:
            left[job_id] = state
    unfinished = list(left)
    if not unfinished:
        print("no unfinished Job")
        return []

    deadline = time.monotonic() + timeout_s
    asked = {}  # job id -> the request Nebius accepted: "cancel" or "delete"
    last = None
    while True:
        for job_id in list(left):
            try:
                left[job_id] = job_state(job_id)
            except RuntimeError as e:
                print(f"{job_id}: couldn't get its state, checking again: {e}")
                continue
            state = left[job_id]
            if state == "DELETED":
                del left[job_id]
                print(f"deleted {job_id}")
                continue
            # Ended: delete it. Not ended and not cancelling yet: cancel it first.
            action = "delete" if state in FINAL else None if state == "CANCELLING" else "cancel"
            if action is None or asked.get(job_id) == action or state == "DELETING":
                continue
            try:
                nebius("ai", "job", action, "--id", job_id, "--async")
                asked[job_id] = action
            except RuntimeError as e:
                refused(job_id, action, e)
        if not left:
            return unfinished
        states = ", ".join(f"{job_id} {state}" for job_id, state in left.items())
        if time.monotonic() > deadline:
            print(f"still there after {timeout_s} s: {states}. Run this again in a few minutes")
            return [job_id for job_id in unfinished if job_id not in left]
        if left != last:
            print(f"waiting: {states}")
        last = dict(left)
        time.sleep(every_s)
