"""Load optional benchmark credentials and forward arguments to bench.py."""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import bench
from providers import KEYS


ASSIGNMENT = re.compile(r"\s*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)\b(.*)")
VALUE = re.compile(
    r"""[ \t]*=[ \t]*(?:'([A-Za-z0-9_-]+)'|"([A-Za-z0-9_-]+)"|([A-Za-z0-9_-]+))"""
    r"(?:[ \t]+#.*)?[ \t]*"
)


def read_credentials(path: Path, names: set[str], *, optional: bool) -> dict[str, str]:
    """Read selected credentials from a UTF-8 dotenv file.

    Args:
        path: Path to a local file with one assignment per line.
        names: Set of environment variable names to read. Other entries are ignored.
        optional: Whether an absent file should be treated as empty.

    Returns:
        A dictionary mapping each selected variable present in the file to its
        nonempty credential string. Raises ValueError on file or format errors.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        if optional:
            return {}
        raise ValueError("Credential file does not exist.") from None
    except (OSError, UnicodeError):
        raise ValueError("Cannot read credential file as UTF-8.") from None

    credentials = {}
    for line in lines:
        assignment = ASSIGNMENT.fullmatch(line)
        if assignment is None:
            continue
        name, suffix = assignment.groups()
        if name not in names:
            continue
        if re.fullmatch(r"""\s*=\s*(?:''|"")?\s*(?:#.*)?""",suffix):
            continue
        if name in credentials:
            raise ValueError(f"Duplicate {name} assignment.")
        value = VALUE.fullmatch(suffix)
        if value is None:
            raise ValueError(f"Invalid {name} assignment.")
        credentials[name] = next(part for part in value.groups() if part is not None)
    return credentials


def main(argv: list[str] | None = None) -> int:
    """Accept CLI arguments as a list of strings, or None to use process arguments.

    Returns the integer exit status from bench.main.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--env-file", type=Path)
    options, benchmark_args = parser.parse_known_args(argv)
    path = options.env_file if options.env_file is not None else Path(".env")
    names = {name for name in KEYS.values() if not os.environ.get(name)}
    try:
        os.environ.update(read_credentials(path, names, optional=options.env_file is None))
    except ValueError as error:
        parser.error(str(error))
    return bench.main(benchmark_args)


if __name__ == "__main__":
    raise SystemExit(main())
