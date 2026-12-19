"""In-memory inventory and derived datasets for one agent session."""

import re
import signal
import threading


GUIDE = """Send one JSON object per action, with an op key and the arguments below.
A dataset is a string handle. The handle "all" contains every station.
Each dataset-producing action returns {"dataset": string, "count": integer}.
Use these operations:
- search(dataset, field, pattern, matched=true): Select rows by whether the field
  matches a Python regex (case-insensitive, dot matches newlines). field and pattern
  are strings, matched is a boolean. Returns a dataset descriptor.
- distinct(dataset, field): Extract unique nonempty lines from the named field
  (string). Returns a dataset descriptor for rows with string id and value.
- inspect(dataset, offset=0, fields omitted): Read up to 20 rows starting at the
  zero-based integer offset. fields is a list of string field names. Omitting it
  includes every field. Every row includes its id. Returns {"rows": list,
  "offset": integer, "total": integer, "next_offset": integer or null}.
- filter(dataset, field, values, matched=true): Select rows by case-sensitive,
  exact line equality with any supplied value, or by exact ID if field is "id".
  field is a string, values is a list of strings or a distinct dataset handle,
  and matched is a boolean. Returns a dataset descriptor.
- combine(left, right, operation): left and right are dataset handles of the same
  kind. operation is "union", "intersection", or "difference" (left minus right).
  Returns a dataset descriptor.
- count(dataset): Returns {"count": integer}.
- evaluate(dataset, fields, question): Classify rows using the question (string)
  and fields (list of string field names). Returns {"yes": dataset descriptor,
  "no": dataset descriptor, "unknown": dataset descriptor}.
- submit(dataset) or submit(ids): Finish with a station dataset handle or an
  explicit list of station ID strings. Returns {"count": integer}.
"""


def _lines(value):
    """Return a list of lines from value, a string or list of strings."""
    chunks = value if isinstance(value, list) else [value]
    return [line for chunk in chunks for line in str(chunk).splitlines() if line]


def _field_text(value):
    """Return value as text, joining a list of strings with newline separators."""
    return "\n".join(value) if isinstance(value, list) else str(value)


def _regex_select(rows, field, pattern, matched):
    """Return qualifying row dictionaries in input order.

    rows is a list of records, field is a field name, pattern is regex text,
    and matched is a boolean indicating whether to keep matching records.
    The scan has one second per 4,000 rows, with a one-second minimum.
    """
    try:
        regex = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    except (re.error, RecursionError, OverflowError) as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("regex search requires the main thread")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("regex search requires an unused real-time timer")

    def timeout(signum, frame):
        """Raise ValueError for the timer signal number and interrupted frame."""
        raise ValueError("regex search timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(1.0, len(rows) / 4000))
        return [
            row for row in rows
            if bool(regex.search(_field_text(row.get(field, "")))) == matched
        ]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class Inventory:
    """Inventory datasets and the submitted station IDs for one session."""

    def __init__(self, cards):
        """Initialize from cards, an ordered list of record dicts with unique string IDs."""
        self.datasets = {"all": ("station", list(cards))}
        self.station_ids = {card["id"] for card in cards}
        self.fields = {
            "station": {"id"} | {key for card in cards for key in card},
            "value": {"id", "value"},
        }
        self.value_ids = {}
        self.submitted = None

    def _dataset(self, name):
        """Resolve the string handle name to a (kind, ordered list of rows) tuple."""
        if not isinstance(name, str) or name not in self.datasets:
            raise ValueError(f"unknown dataset: {name}")
        return self.datasets[name]

    def _store(self, kind, rows):
        """Store rows, an ordered record list, under the string kind and return a descriptor."""
        name = f"d{len(self.datasets)}"
        self.datasets[name] = kind, rows
        return {"dataset": name, "count": len(rows)}

    def _project(self, kind, rows, fields):
        """Return ordered row dictionaries with id and requested fields.

        kind is the dataset kind string, rows is an ordered list of records,
        and fields is a list of field names or None for all fields.
        """
        if fields is None:
            return [dict(row) for row in rows]
        if not isinstance(fields, list) or any(
            not isinstance(field, str) or field not in self.fields[kind] for field in fields
        ):
            raise ValueError("fields must be a list of field names for the dataset")
        return [{"id": row["id"], **{field: row.get(field) for field in fields}} for row in rows]

    def execute(self, action, evaluate):
        """Run action, a JSON object with op and named arguments specified in GUIDE.

        evaluate is a callable accepting an ordered list of projected row dicts
        and a question string. It returns an ID-to-label dict with labels yes,
        no, or unknown. Missing IDs are assigned unknown.

        Return a JSON-ready result dict with operation-specific keys per GUIDE.
        Raise ValueError for invalid actions.
        """
        if not isinstance(action, dict):
            raise ValueError("action must be an object")
        op = action.get("op")
        if op == "combine":
            return self._combine(action)
        if op == "submit":
            return self._submit(action)
        if op not in ("search", "distinct", "inspect", "count", "filter", "evaluate"):
            raise ValueError(f"unknown operation: {op}")
        kind, rows = self._dataset(action.get("dataset"))
        if op == "count":
            return {"count": len(rows)}
        if op == "inspect":
            offset = action.get("offset", 0)
            if type(offset) is not int or offset < 0:
                raise ValueError("offset must be a nonnegative integer")
            end = offset + 20
            return {
                "rows": self._project(kind, rows[offset:end], action.get("fields")),
                "offset": offset, "total": len(rows),
                "next_offset": end if end < len(rows) else None,
            }
        if op == "evaluate":
            question = action.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question must be a nonempty string")
            fields = action.get("fields")
            if not isinstance(fields, list):
                raise ValueError("evaluate requires a list of fields")
            projected = self._project(kind, rows, fields)
            labels = evaluate(projected, question) if projected else {}
            buckets = {label: [] for label in ("yes", "no", "unknown")}
            if not isinstance(labels, dict) or any(
                label not in ("yes", "no", "unknown") for label in labels.values()
            ):
                raise ValueError("invalid evaluation labels")
            for row in rows:
                buckets[labels.get(row["id"], "unknown")].append(row)
            return {label: self._store(kind, group) for label, group in buckets.items()}
        field = action.get("field")
        if not isinstance(field, str) or field not in self.fields[kind]:
            raise ValueError(f"unknown field: {field}")
        if op == "distinct":
            values = dict.fromkeys(line for row in rows for line in _lines(row.get(field, "")))
            result = []
            for value in values:
                value_id = self.value_ids.setdefault(value, f"v{len(self.value_ids) + 1}")
                result.append({"id": value_id, "value": value})
            return self._store("value", result)
        matched = action.get("matched", True)
        if not isinstance(matched, bool):
            raise ValueError("matched must be a boolean")
        if op == "search":
            pattern = action.get("pattern")
            if not isinstance(pattern, str):
                raise ValueError("pattern must be a string")
            return self._store(kind, _regex_select(rows, field, pattern, matched))
        values = action.get("values")
        if isinstance(values, str):
            source_kind, source_rows = self._dataset(values)
            if source_kind != "value":
                raise ValueError("values must reference a distinct dataset")
            values = [row["value"] for row in source_rows]
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError("values must be a list of strings or a distinct dataset handle")
        allowed = set(values)
        selected = [
            row for row in rows if bool(allowed.intersection(
                [row["id"]] if field == "id" else _lines(row.get(field, ""))
            )) == matched
        ]
        return self._store(kind, selected)

    def _combine(self, action):
        """Return a combined dataset descriptor using handles and operation in action dict."""
        left_kind, left = self._dataset(action.get("left"))
        right_kind, right = self._dataset(action.get("right"))
        if left_kind != right_kind:
            raise ValueError("combine requires dataset handles of the same kind")
        operation = action.get("operation")
        if operation == "union":
            rows = list({row["id"]: row for row in [*left, *right]}.values())
        elif operation in ("intersection", "difference"):
            right_ids = {row["id"] for row in right}
            rows = [row for row in left if (row["id"] in right_ids) == (operation == "intersection")]
        else:
            raise ValueError("invalid combine operation")
        return self._store(left_kind, rows)

    def _submit(self, action):
        """Record submitted station IDs from the action dict and return their count."""
        if ("dataset" in action) == ("ids" in action):
            raise ValueError("submit requires either dataset or ids")
        if "dataset" in action:
            kind, rows = self._dataset(action["dataset"])
            if kind != "station":
                raise ValueError("submit requires a station dataset")
            ids = [row["id"] for row in rows]
        else:
            ids = action["ids"]
        if not isinstance(ids, list) or any(
            not isinstance(item, str) or item not in self.station_ids for item in ids
        ):
            raise ValueError("submit requires known station IDs")
        self.submitted = set(ids)
        return {"count": len(self.submitted)}
