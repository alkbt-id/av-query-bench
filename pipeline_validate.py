"""Validate collection pipeline steps and derive the resulting field schema."""

import json
import re


MAX_STEPS = 12
MAX_TEXT_LENGTH = 4096
MAX_IN_VALUES = 1000

_ARGUMENTS = {
    "split": {"field", "separator"},
    "expand": {"field"},
    "select": {"fields"},
    "distinct": {"fields"},
    "filter": {"field", "test", "value"},
    "lower": {"field"},
    "trim": {"field"},
    "union": {"dataset"},
    "intersect": {"dataset"},
    "difference": {"dataset"},
}


class PipelineError(ValueError):
    """Keep the original exception text for replay of recorded sessions."""
    def __init__(self, original, feedback):
        """original (str) is the historical error, feedback (str) the tool diagnostic.
        Initialize the exception in place and return None.
        """
        super().__init__(original)
        self.feedback = feedback


def describe(fields):
    """fields maps column names to type strings. Return a schema string in column order."""
    return ", ".join(f"{name}: {kind}" for name, kind in fields.items())


def label(value):
    """value is a JSON argument. Return a short quoted name or its type, never row contents."""
    return json.dumps(value[:48], ensure_ascii=False) if isinstance(value, str) else type(value).__name__


def _name(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= MAX_TEXT_LENGTH


def _text(value):
    return isinstance(value, str) and len(value) <= MAX_TEXT_LENGTH


def _schema(fields):
    if not isinstance(fields, dict) or any(
        not _name(name) or kind not in ("text", "array") for name, kind in fields.items()
    ):
        raise ValueError("field schema must map names to text or array")


def _filter(step):
    test = step["test"]
    value = step["value"]
    if not isinstance(step.get("negate", False), bool):
        raise ValueError("negate must be a boolean")
    if test == "in":
        if not isinstance(value, list) or len(value) > MAX_IN_VALUES or not all(map(_text, value)):
            raise PipelineError("in requires an array of at most 1000 bounded strings",
                                f"in expects value as an array of up to {MAX_IN_VALUES} strings of at most {MAX_TEXT_LENGTH} characters each.")
        return
    if test not in ("equals", "contains", "matches") or not _text(value):
        detail = (f"{test} expects one string of up to {MAX_TEXT_LENGTH} characters. Use in for a list of exact values."
                  if test in ("equals", "contains", "matches") else
                  f"Unknown test {label(test)}. Use equals, contains, matches or in.")
        raise PipelineError("equals, contains, and matches require a bounded string", detail)
    if test == "matches":
        try:
            re.compile(value, re.IGNORECASE | re.DOTALL)
        except (re.error, OverflowError, RecursionError) as exc:
            raise ValueError(f"invalid regular expression: {exc}") from exc


def _step(fields, schemas, step, legacy_distinct, whole_arrays, array_mode):
    """fields maps names to types, schemas maps handles to such maps, step is a
    JSON operation. legacy_distinct (bool) enables the archived whole-row form.
    whole_arrays (bool) compares whole array values in archived explicit distinct.
    array_mode (bool) enables elementwise array operations and rejects explicit expansion.
    Return the resulting field map in output order.
    """
    if not isinstance(step, dict):
        hint = ('Put "negate": true inside the filter object.' if step == "negate"
                else 'Each step must be a JSON object containing op and its arguments.')
        raise PipelineError("step must be an object", hint)
    op = step.get("op")
    if array_mode and op == "expand":
        raise PipelineError("unknown operation", "Use distinct with the relevant fields to list individual values.")
    if not isinstance(op, str) or op not in _ARGUMENTS:
        allowed = (name for name in _ARGUMENTS if not array_mode or name != "expand")
        raise PipelineError("unknown operation", f"Unknown step {label(op)}. Use one of: {', '.join(allowed)}.")
    required = _ARGUMENTS[op] | {"op"}
    if legacy_distinct and op == "distinct":
        required = {"op"}
    optional = {"negate"} if op == "filter" else set()
    if required - step.keys() or step.keys() - required - optional:
        issues = []
        if required - step.keys():
            issues.append("Missing: " + ", ".join(sorted(required - step.keys())))
        extra = step.keys() - required - optional
        if extra:
            issues.append("Unexpected: " + ", ".join(sorted(label(k) for k in extra)[:3]))
        if op == "distinct":
            names = step.get("fields", [step.get("field")])
            valid = isinstance(names, list) and names and all(_name(n) and n in fields for n in names)
            target = json.dumps(list(dict.fromkeys(names))) if valid else "the columns to compare"
            if legacy_distinct:
                issues.append(f"distinct takes no arguments and compares whole rows. First use select with fields set to {target}, then distinct")
            else:
                issues.append(f"distinct requires a nonempty fields array and returns only those columns. Available: {', '.join(fields)}")
                if valid:
                    issues.append(f'Use "fields": {target}')
        raise PipelineError(f"invalid arguments for {op}", ". ".join(issues) + ".")

    if "field" in step:
        field = step["field"]
        expected = "array" if op == "expand" else "text"
        accepted = (expected, "array") if array_mode and op in ("filter", "lower", "trim") else (expected,)
        if not _name(field) or fields.get(field) not in accepted:
            if array_mode:
                types = " or ".join(accepted)
                raise PipelineError(f"{op} requires an existing {types} field",
                                    f"Choose a {types} field for {op}. Available fields: {describe(fields)}.")
            detail = f"Unknown field {label(field)}. Available fields: {describe(fields)}."
            if _name(field) and field in fields:
                hint = ("Use split first for delimited text." if expected == "array"
                        else "Use expand first to work on individual elements.")
                detail = f"Field {field} is {fields[field]}, expected {expected}. {hint}"
            raise PipelineError(f"{op} requires an existing {expected} field", detail)
        if field == "id" and op != "filter":
            raise ValueError(f"{op} cannot transform id")

    if op == "split":
        if not _text(step["separator"]) or not step["separator"]:
            raise ValueError("split requires a nonempty bounded separator string")
        fields[field] = "array"
    elif op == "expand":
        fields[field] = "text"
    elif op == "select" or (op == "distinct" and not legacy_distinct):
        names = step["fields"]
        if not isinstance(names, list) or not names or any(
            not _name(name) or name not in fields for name in names
        ):
            unknown = next((label(n) for n in names if not _name(n) or n not in fields), None) if isinstance(names, list) else None
            reason = f"Unknown field {unknown}. " if unknown else ""
            raise PipelineError(f"{op} requires a nonempty array of existing fields",
                                reason + f"Supply fields as a nonempty array of names from: {describe(fields)}.")
        if len(names) != len(set(names)):
            raise ValueError(f"{op} fields must be unique")
        if op == "distinct" and not whole_arrays:
            return dict.fromkeys(names, "text")
        return {name: fields[name] for name in names}
    elif op == "filter":
        _filter(step)
    elif "dataset" in step:
        dataset = step["dataset"]
        if not _name(dataset) or dataset not in schemas:
            raise PipelineError("unknown dataset", f"Unknown dataset {label(dataset)}. Available: {', '.join(schemas)}.")
        if fields != schemas[dataset]:
            raise PipelineError(f"{op} requires identical field names and types",
                                f"Current fields: {describe(fields)}. {dataset}: {describe(schemas[dataset])}. "
                                "Use matching names and types on both sides. Use select to keep only comparison columns.")
    return fields


def validate(steps, fields, schemas, *, legacy_distinct=False, whole_arrays=False, array_mode=False):
    """Validate step arguments and field types without accessing dataset rows.

    steps — list[dict], one to twelve JSON objects in execution order. Each
        object contains an op string and that operation's named arguments.
    fields — dict[str, str], input field names mapped to "text" or "array".
    schemas — dict[str, dict[str, str]], existing dataset handles mapped to
        schemas with the same structure as fields.

    legacy_distinct — bool, allow the old no-argument form only for archived sessions.
    whole_arrays — bool, retain array types in explicit distinct for archived sessions.
    array_mode — bool, allow filter, lower and trim on text or arrays, and reject
        explicit expansion. Filter preserves row schema and lower/trim retain array types.

    Returns a new dict[str, str] of output field names and types in field order.
    select and distinct set the order to their field lists. By default, distinct
    changes array columns to text by expanding each selected array. Raises ValueError on
    invalid input.
    """
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise PipelineError("pipeline requires 1 to 12 steps",
                            f"query.steps must be a JSON array of 1 to {MAX_STEPS} objects. Split longer pipelines across queries.")
    _schema(fields)
    if not isinstance(schemas, dict):
        raise ValueError("schemas must map dataset handles to field schemas")
    for dataset, schema in schemas.items():
        if not _name(dataset):
            raise ValueError("invalid dataset handle")
        _schema(schema)

    output = fields.copy()
    for index, step in enumerate(steps, start=1):
        try:
            output = _step(output, schemas, step, legacy_distinct, whole_arrays, array_mode)
        except ValueError as exc:
            op = step.get("op") if isinstance(step, dict) else None
            name = f" ({op})" if isinstance(op, str) and op in _ARGUMENTS and not (array_mode and op == "expand") else ""
            detail = getattr(exc, "feedback", str(exc))
            raise PipelineError(f"step {index}: {exc}", f"step {index}{name}: {detail}") from exc
    return output
