"""Export anonymized compact journals or verify the public artifact offline.

Run `python3 public_results.py verify` from the project root.
With the original journals and data available, run `python3 public_results.py export`.
Station N is the Nth lexicographically sorted synthetic ID (zero-based).
Each mask is padded base64 over ceil(station_count / 8) bytes, with rank N
represented by bit N % 8 of byte N // 8, least significant bit first.
"""

import argparse
import base64
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "docs/data/compact.json"
SERIES = re.compile(r"(?:^|[-_])(compact-0[45])$")
SYNTHETIC = re.compile(r"syn-[0-9a-f]{12}")
OPS = {"split", "select", "distinct", "filter", "lower", "trim", "union",
       "intersect", "difference"}
MODELS = {
    "anthropic": {"claude-haiku-5-5"},
    "openai": {"gpt-6-luna"},
    "ollama": {"qwen3.8:27b-q8_0"},
    "openrouter": {"qwen/qwen3-30b-a3b", "qwen/qwen3-next-80b-a3b-instruct",
                   "qwen/qwen3.5-122b-a10b", "qwen/qwen3-235b-a22b-2507",
                   "qwen/qwen3.5-397b-a17b"},
}
BUCKETS = ("with", "without", "neutral")
STATUS = {"done", "error", "interrupted"}


def read_json(path):
    """Read a UTF-8 JSON file at path (Path) and return its decoded value."""
    return json.loads(path.read_bytes())


def encode(ids, ranks):
    """Encode station IDs (iterable[str]) using ranks (dict[str, int]).

    Ranks are consecutive zero-based indices in the public station universe.
    Return a base64 mask string in least-significant-bit-first rank order.
    """
    mask = bytearray((len(ranks) + 7) // 8)
    for station in ids:
        index = ranks[station]
        mask[index // 8] |= 1 << (index % 8)
    return base64.b64encode(mask).decode("ascii")


def decode(mask, size):
    """Decode mask (base64 str) for size (int station count) to an integer bitset.

    Station rank zero is the least significant bit of the returned integer.
    """
    raw = base64.b64decode(mask, validate=True)
    bits = int.from_bytes(raw, "little")
    if len(raw) != (size + 7) // 8 or bits.bit_length() > size:
        raise ValueError("Invalid station mask size or padding")
    return bits


def score(selected, expected, neutral):
    """Score integer bitsets selected (submitted), expected (gold), neutral (ignored).

    Return a dict with integer tp/fp/fn and string precision, recall and f1
    rounded to four decimals, following the original benchmark convention.
    """
    selected &= ~neutral
    expected &= ~neutral
    tp = bin(selected & expected).count("1")
    fp = bin(selected & ~expected).count("1")
    fn = bin(expected & ~selected).count("1")
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": f"{tp / (tp + fp or 1):.4f}",
        "recall": f"{tp / (tp + fn or 1):.4f}",
        "f1": f"{2 * tp / (2 * tp + fp + fn or 1):.4f}",
    }


def error_code(message):
    """Map message (str, raw journal error) to a fixed public category string."""
    if message == "No native call":
        return "no_native_call"
    if 'Missing: fields. Unexpected: "field"' in message:
        return "expected_fields_array"
    if "Unknown dataset" in message:
        return "unknown_dataset"
    if "Choose a text field for split" in message:
        return "split_requires_text_field"
    return "other"


def evidence(task, vocabulary):
    """Extract ordered public events from task (dict, one saved execution).

    vocabulary (set[str]) contains exact software titles from committed inputs.
    Return a list of tool and error dicts with turn, tool kind and allowlisted
    operation codes, catalog/count fields and exact software IN values.
    """
    output = []
    turn = 0
    for event in task["events"]:
        kind = event["kind"]
        if kind == "request":
            turn = event["turn"]
        if kind not in {"query", "inspect", "submit", "failure"}:
            continue
        item = {"kind": kind, "turn": event.get("turn", turn)}
        result = event.get("result") or {}
        action = event.get("action") or {}
        for key in ("count", "offset", "total", "next_offset", "reviewed", "remaining"):
            if type(result.get(key)) is int:
                item[key] = result[key]
        if type(result.get("rows")) is list:
            item["page_rows"] = len(result["rows"])
        for source, key in ((action, "input_dataset"), (result, "output_dataset")):
            value = source.get("dataset", "")
            if isinstance(value, str) and re.fullmatch(r"all|d[0-9]+", value):
                item[key] = value
        if kind == "failure" or "error" in result:
            item["error"] = error_code(event.get("message") or result.get("error") or "")
        if kind == "query":
            item["steps"] = []
            for step in action.get("steps", []):
                op = step.get("op")
                public = {"op": op if op in OPS else "other"}
                if step.get("field") == "software" or step.get("fields") == ["software"]:
                    public["field"] = "software"
                if op == "filter" and step.get("test") in {"in", "contains", "matches", "equals"}:
                    public["test"] = step["test"]
                    public["negate"] = bool(step.get("negate"))
                    if public.get("field") == "software" and public["test"] == "in":
                        values = step["value"]
                        if not isinstance(values, list) or not set(values) <= vocabulary:
                            raise ValueError("Software IN list contains an unverified title")
                        public["values"] = values
                item["steps"].append(public)
        output.append(item)
    return output


def system_text(request):
    """Return the leading system instruction string from request (provider JSON dict)."""
    return request.get("system") or request.get("instructions") or request["messages"][0]["content"]


def export(runs, inventory):
    """Build the public artifact dict from runs (Path) and inventory (Path).

    runs is the saved journals directory. inventory is the JSON software fixture
    used to validate publication of exact tool filter values. Both are read-only.
    """
    vocabulary = {title for card in read_json(inventory) for title in card["software"].splitlines()}
    vocabulary.add("AVG AntiVirus")  # Audited model-supplied variant absent from the fixture.
    attempts = []
    instruction = None
    gold_sets = ranks = masks = None
    for path in sorted(runs.rglob("task-*.json")):
        series = next((match[1] for part in path.relative_to(runs).parts[:-1]
                       if (match := SERIES.search(part))), None)
        if series is None or path.name.startswith("task-plan-"):
            continue
        task = read_json(path)
        if task.get("mode") != 1 or type(task.get("target")) is not bool:
            continue
        provider, model, target, status = (task[key] for key in ("provider", "model", "target", "status"))
        if model not in MODELS.get(provider, set()) or status not in STATUS:
            raise ValueError("Unrecognized publication route or status")
        gold = read_json(path.with_name("gold.json"))
        sets = {key: set(gold[key]) for key in BUCKETS}
        if gold_sets is None:
            gold_sets = sets
            universe = set.union(*sets.values())
            if len(universe) != 100_000 or not all(SYNTHETIC.fullmatch(station) for station in universe):
                raise ValueError("Expected 100,000 synthetic station IDs")
            ranks = {station: index for index, station in enumerate(sorted(universe))}
            masks = {key: encode(gold[key], ranks) for key in BUCKETS}
        if sets != gold_sets:
            raise ValueError("Gold snapshots disagree")
        selected_mask = None
        metrics = None
        bucket = "with" if target else "without"
        if status == "done":
            selected = set(task["selected"])
            selected_mask = encode(selected, ranks)
            metrics = score(decode(selected_mask, len(ranks)),
                            decode(masks[bucket], len(ranks)),
                            decode(masks["neutral"], len(ranks)))
        if series == "compact-05":
            saved = system_text(read_json(path.with_name(f"execution-prompt-{int(target)}.json")))
            if instruction is not None and saved != instruction:
                raise ValueError("Compact-05 system instructions differ")
            instruction = saved
        attempts.append({"series": series, "provider": provider, "model": model, "target": bucket,
                         "status": status, "selected": selected_mask, "metrics": metrics,
                         "events": evidence(task, vocabulary)})
    return {"schema": 1, "station_count": len(ranks), "gold": masks,
            "compact_05_system": instruction, "attempts": attempts}


def verify(artifact):
    """Verify artifact (dict) and return recomputed metrics in public attempt order.

    Each returned list element is a metric dict for a submission or None for an
    incomplete attempt. A ValueError indicates invalid or inconsistent evidence.
    """
    if artifact["schema"] != 1 or artifact["station_count"] != 100_000:
        raise ValueError("Unsupported artifact schema or station count")
    size = artifact["station_count"]
    gold = {key: decode(artifact["gold"][key], size) for key in BUCKETS}
    if tuple(bin(gold[key]).count("1") for key in BUCKETS) != (50_000, 48_750, 1_250):
        raise ValueError("Gold cardinalities differ")
    if bin(gold["with"] | gold["without"] | gold["neutral"]).count("1") != size:
        raise ValueError("Gold masks do not partition the universe")
    expected = {(series, provider, model, target)
                for series in ("compact-04", "compact-05")
                for provider, models in MODELS.items() for model in models
                for target in ("with", "without")}
    output = []
    for row in artifact["attempts"]:
        identity = tuple(row[key] for key in ("series", "provider", "model", "target"))
        if identity not in expected or row["status"] not in STATUS:
            raise ValueError("Unexpected or duplicate attempt")
        expected.remove(identity)
        computed = None
        if row["status"] == "done":
            selected = decode(row["selected"], size)
            counts = [event["count"] for event in row["events"]
                      if event["kind"] == "submit" and "count" in event]
            if counts != [bin(selected).count("1")]:
                raise ValueError("Submission count differs from decoded selection")
            computed = score(selected, gold[row["target"]], gold["neutral"])
        elif row["selected"] is not None:
            raise ValueError("Selection supplied for incomplete attempt")
        if computed != row["metrics"]:
            raise ValueError(f"Metric mismatch for {identity}")
        output.append(computed)
    if expected:
        raise ValueError("Missing attempts")
    return output


def main():
    """Parse CLI arguments and either export local evidence or print verified scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify"))
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/inventory.json")
    args = parser.parse_args()
    if args.action == "export":
        artifact = export(args.runs, args.inventory)
        verify(artifact)
        args.artifact.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
        return
    artifact = read_json(args.artifact)
    for row, metrics in zip(artifact["attempts"], verify(artifact)):
        label = " ".join(row[key] for key in ("series", "provider", "model", "target"))
        print(label, json.dumps(metrics) if metrics is not None else row["status"])


if __name__ == "__main__":
    main()
