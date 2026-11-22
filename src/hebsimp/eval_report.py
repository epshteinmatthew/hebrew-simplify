"""Write the evaluation's markdown report and the blind human rating sheet.

Example:
    report_lines({"copy": scores, "fallback_only": scores}, notes=[...])
    ->  ["# System comparison", "", "| system | pass rate | ...", ...]

The rating sheet hides which system wrote each output behind a code; the
key is in a separate file, so a rater cannot tell the systems apart.
"""

import random
import string
from collections import defaultdict
from pathlib import Path

from hebsimp.config import RANDOM_SEED, RATING_SEED_OFFSET, REPORTS_DIR
from hebsimp.csv_io import read_csv_rows, write_csv_atomic
from hebsimp.evaluation import SystemOutput

RATING_PATH = REPORTS_DIR / "human_rating.csv"
RATING_KEY_PATH = REPORTS_DIR / "human_rating_key.csv"
RATING_COLUMNS = ("meaning_kept", "simpler", "fluent")
RATING_HEADER = ["row", "source", "output", "system_code", *RATING_COLUMNS]

# (metric key, column title, number format)
METRIC_COLUMNS = (
    ("pass_rate", "pass rate", "{:.1%}"),
    ("mean_similarity", "similarity", "{:.3f}"),
    ("share_unchanged", "unchanged", "{:.1%}"),
    ("hard_words_remaining", "hard words left", "{:.2f}"),
    ("length_ratio", "length ratio", "{:.2f}"),
    ("sari", "SARI", "{:.1f}"),
    ("seconds_per_sentence", "s/sentence", "{:.2f}"),
)


def format_value(value, pattern: str) -> str:
    return "-" if value is None else pattern.format(value)


def metrics_table(scores: dict[str, dict], group: str) -> list[str]:
    """Return a markdown table with one row per system for one group."""
    titles = " | ".join(title for _key, title, _pattern in METRIC_COLUMNS)
    lines = [f"| system | n | {titles} |", "|---" * (len(METRIC_COLUMNS) + 2) + "|"]
    for system, by_group in scores.items():
        if group not in by_group:
            continue
        metrics = by_group[group]
        cells = []
        for key, _title, pattern in METRIC_COLUMNS:
            cells.append(format_value(metrics[key], pattern))
        lines.append(f"| {system} | {metrics['count']} | {' | '.join(cells)} |")
    return lines


def path_lines(scores: dict[str, dict], group: str) -> list[str]:
    lines = []
    for system, by_group in scores.items():
        paths = by_group.get(group, {}).get("paths")
        if paths:
            shares = ", ".join(f"{path} {share:.0%}" for path, share in paths.items())
            lines.append(f"- {system}: {shares}")
    return lines


def all_groups(scores: dict[str, dict]) -> list[str]:
    groups = []
    for by_group in scores.values():
        for group in by_group:
            if group not in groups:
                groups.append(group)
    return groups


def report_lines(
    scores: dict[str, dict], notes: list[str], sizes: dict[str, str]
) -> list[str]:
    """Return the report: notes first, then one table per dataset and bucket."""
    lines = ["# System comparison", "", *notes, ""]
    lines += ["Model sizes on disk:", ""]
    for system, size in sizes.items():
        lines.append(f"- {system}: {size}")
    lines.append("")
    for group in all_groups(scores):
        lines += [f"## {group}", "", *metrics_table(scores, group), ""]
        paths = path_lines(scores, group)
        if paths:
            lines += ["Ladder paths:", "", *paths, ""]
    return lines


# --- The blind rating sheet ------------------------------------------------------


def system_codes(systems: list[str]) -> dict[str, str]:
    """Return a shuffled letter code for each system: {"seq2seq_hybrid": "C", ...}."""
    letters = list(string.ascii_uppercase[: len(systems)])
    random.Random(RANDOM_SEED + RATING_SEED_OFFSET).shuffle(letters)
    return dict(zip(systems, letters, strict=True))


def rating_rows(
    outputs_by_system: dict[str, list[SystemOutput]], ids: list[str]
) -> tuple[list[list], list[list]]:
    """Return the shuffled sheet rows and the key rows (row number, system)."""
    codes = system_codes(sorted(outputs_by_system))
    entries = []
    for system, outputs in outputs_by_system.items():
        for output in outputs:
            if output.dataset == "test" and output.id in ids:
                entries.append((output, system))
    random.Random(RANDOM_SEED + RATING_SEED_OFFSET).shuffle(entries)
    sheet = []
    key = []
    for row_number, (output, system) in enumerate(entries, start=1):
        sheet.append(
            [row_number, output.source, output.output, codes[system], "", "", ""]
        )
        key.append([row_number, codes[system], system, output.id])
    return sheet, key


def write_rating_sheet(
    outputs_by_system: dict[str, list[SystemOutput]], ids: list[str], force: bool
) -> Path | None:
    """Write the sheet and its key, unless a sheet exists (it may be filled in)."""
    if RATING_PATH.exists() and not force:
        print(
            f"{RATING_PATH} exists (it may be filled in); pass --force to replace it."
        )
        return None
    sheet, key = rating_rows(outputs_by_system, ids)
    write_csv_atomic(RATING_PATH, RATING_HEADER, sheet, force=True)
    write_csv_atomic(
        RATING_KEY_PATH, ["row", "system_code", "system", "id"], key, force=True
    )
    return RATING_PATH


def rating_means() -> dict[str, dict[str, float]]:
    """Return the mean 1-5 rating per system and column, from the filled sheet."""
    systems = {}
    for row in read_csv_rows(RATING_KEY_PATH):
        systems[row["row"]] = row["system"]
    totals: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in read_csv_rows(RATING_PATH):
        for column in RATING_COLUMNS:
            value = row[column].strip()
            if value.isdigit():
                totals[systems[row["row"]]][column].append(int(value))
    means = {}
    for system, columns in totals.items():
        means[system] = {name: sum(v) / len(v) for name, v in columns.items()}
    return means
