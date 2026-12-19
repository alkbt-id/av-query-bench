"""Collect or replay reviewed plans on the local Ollama model."""

import argparse
import fcntl
import hashlib
import json
import time
from copy import deepcopy
from datetime import datetime, timezone

import ollama_pipeline as local
import router_trials
from plan_c import EXECUTE
from short_screen import stop_reason


MODEL = "qwen3.8:27b-q8_0"
VARIANT = "arrays-observed-pages"
OUT = local.OUT.parent / f"ollama-{VARIANT}"
TARGETS = (False, True)
PLANNING_INSTRUCTION = (
    "\n\nThis turn is planning only. Reply with a short numbered plan in plain text. "
    "Do not call or simulate tools. Stop after the plan and wait for an execution request."
)


def payload(model, target):
    """model (str) is the local tag and target (bool) selects the question.
    Return the Ollama request dict with the shared messages and tool schemas.
    """
    if model != MODEL:
        raise ValueError(f"Expected local model {MODEL}")
    reference = router_trials.request(VARIANT, target)
    body = local.payload(model, target)
    body.update(messages=reference["messages"], tools=reference["tools"])
    return body


def planning_request(target, *, plan_only_text=False):
    """target (bool) selects the question; plan_only_text (bool) adds a plain
    text planning instruction. Return the tool-free local plan request dict.
    """
    body = payload(MODEL, target)
    body.pop("tools")
    if plan_only_text:
        body["messages"][0]["content"] += PLANNING_INSTRUCTION
    return body


def read(path):
    """path (Path) is a JSON file. Return its decoded value."""
    return json.loads(path.read_bytes())


def prepare():
    """Read and verify the frozen inventory. Return manifest, cards, sources and gold."""
    reference = local.OUT
    manifest = read(reference / "manifest.json")
    entry, = (entry for entry in manifest["models"] if entry["model"] == MODEL)
    cards, sources = local.control.build()
    gold = local.control.partition(sources)
    if (len(cards) != 100_000 or len(cards) != manifest["stations"]
            or sources != read(reference / "sources.json")
            or gold != read(reference / "gold.json")
            or manifest["questions"] != list(local.pilot.QUESTIONS)
            or manifest["turns"] != local.pilot.SCALE_TURNS
            or manifest["tool_calls"] != local.pilot.SCALE_OPS):
        raise ValueError("Frozen local snapshot or protocol changed")
    manifest.update(provider="ollama", models=[entry], control=reference.name,
                    software_type="array", diagnostic=VARIANT)
    return manifest, cards, sources, gold


def collect(path, target, body):
    """path (Path) is a new plan journal, target (bool) selects the question,
    and body (dict) is a tool-free Ollama request. Return the public journal dict.
    """
    task = dict(provider="ollama", model=MODEL, mode="plan", target=target,
                initial_request=deepcopy(body), status="running", events=[],
                started_utc=datetime.now(timezone.utc).isoformat())
    with path.open("x") as output:
        json.dump(task, output)
    start = time.monotonic()
    task["events"].append(dict(kind="request", turn=0, stage="plan"))
    local.pilot.save(path, task)
    try:
        raw = local.providers._request("ollama", body)
        message = raw.get("message") or {}
        reason = raw.get("done_reason")
        task["events"].append(dict(
            kind="response", stage="plan", seconds=time.monotonic() - start,
            reason=reason, thinking=bool(message.get("thinking")),
            stats=dict(input_tokens=raw.get("prompt_eval_count"), output_tokens=raw.get("eval_count")),
        ))
        plan = message.get("content")
        if reason != "stop" or message.get("tool_calls") or not isinstance(plan, str) or not plan.strip():
            raise RuntimeError("Expected a complete public plan without tool calls")
        task.update(status="planned", plan=plan.strip())
        task["events"].append(dict(kind="plan", turn=0))
    except RuntimeError as exc:
        task.update(status="error", error=str(exc)[:180])
    finally:
        local.pilot.save(path, task)
    return task


def approved(requests, digests):
    """requests maps target booleans to planning dicts. digests contains the
    two reviewed journal SHA-256 strings (without AV then with AV).
    Return the public plan texts indexed by target.
    """
    plans = {}
    for target, digest in zip(TARGETS, digests):
        path = OUT / f"task-plan-{int(target)}.json"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Plan changed since review: {path.name}")
        task = json.loads(data)
        plan = task.get("plan")
        if (task.get("status") != "planned" or task.get("target") is not target
                or task.get("model") != MODEL or task.get("provider") != "ollama"
                or task.get("initial_request") != requests[target]
                or not isinstance(plan, str) or not plan.strip()):
            raise ValueError(f"Missing matching public plan: {path.name}")
        plans[target] = plan
    return plans


class Session:
    provider = "ollama"
    inspect_progress = True
    array_mode = True
    spent = 0

    def __init__(self, plan):
        """plan (str) is the reviewed public plan."""
        self.plan = plan

    def prepare_plan(self, body, task, event):
        """Replay the public plan in body (request dict) and task (journal dict).
        event (callable) checkpoints the replay. Return None.
        """
        task["plan"] = self.plan
        body["messages"].extend([
            {"role": "assistant", "content": self.plan},
            {"role": "user", "content": EXECUTE},
        ])
        event("plan", turn=0, replay=True)

    def chat(self, body):
        """body (dict) is the native chat request. Return Ollama's response dict."""
        return local.providers._request("ollama", body)


def run(live, digests=None, *, plan_only_text=False):
    """live (bool) enables localhost calls; digests is None to plan or a pair
    of reviewed SHA-256 strings to replay. plan_only_text (bool) adds the
    extra instruction to plan requests and the execution manifest. Return None.
    """
    manifest, cards, sources, gold = prepare()
    requests = {target: planning_request(target, plan_only_text=plan_only_text)
                for target in TARGETS}
    for target, body in requests.items():
        path = OUT / f"prompt-{int(target)}.json"
        router_trials.verify_or_store(path, body, create=not live and digests is None)
    plans = approved(requests, digests) if digests is not None else None
    if plans is not None:
        manifest["reviewed_plans"] = list(digests)
        if plan_only_text:
            manifest["planning_instruction"] = PLANNING_INSTRUCTION
        for name, data in (("manifest", manifest), ("sources", sources), ("gold", gold)):
            path = OUT / f"{name}.json"
            if live or path.exists():
                router_trials.verify_or_store(path, data, create=live)
    if not live:
        print(MODEL, "execution verified" if plans is not None else "planning snapshots verified")
        return

    if MODEL not in {model["model"] for model in local.providers.discover()}:
        raise RuntimeError(f"Local model is unavailable: {MODEL}")
    details = manifest["models"][0]["details"]
    for target in TARGETS:
        if plans is None:
            path = OUT / f"task-plan-{int(target)}.json"
            if not path.exists():
                print(target, collect(path, target, requests[target])["status"], flush=True)
            continue
        path = OUT / f'task-{MODEL.replace(":", "_")}-1-{int(target)}.json'
        if not path.exists():
            task = local.run_task(path, MODEL, details, target, cards, payload_factory=payload,
                                  session=Session(plans[target]), screen=stop_reason)
            print(target, task["status"], flush=True)
    if plans is not None:
        local.report(OUT)


def main():
    """Parse the CLI and serialize access to the local trial folder."""
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="authorize calls to local Ollama")
    parser.add_argument("--plan-only-text", action="store_true",
                        help="add an explicit plain-text instruction to planning requests")
    parser.add_argument("--execute", nargs=2, metavar=("SHA0", "SHA1"),
                        help="replay reviewed plans in order without AV, then with AV")
    args = parser.parse_args()
    if args.plan_only_text:
        OUT = OUT.with_name(OUT.name + "-plan-text")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.live, args.execute, plan_only_text=args.plan_only_text)


if __name__ == "__main__":
    main()
