"""Recompute the historical study's timing tables from its published CSVs."""

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import median

DATA = Path(__file__).parent / "data"
BLOCKS = {"Race": 28, "Fifth": 16}
DECODE_CLOCKS = ("decode", "exposure", "inspection")
CLOCKS = (
    "decode",
    "exposure",
    "request",
    "request_exposed",
    "prep_request",
    "prep_exposed",
    "job",
    "inspection",
)
MATRIX_BYTES = 6_171_394_048
KV_BYTES = 36_864
POSITIONS = range(4096, 4223)
Row = dict[str, str]
TrialTimes = dict[tuple[str, str, str], list[int]]


def rows(table: str) -> Iterator[Row]:
    with (DATA / f"{table}.csv").open(newline="") as file:
        yield from csv.DictReader(file)


def check(row: Row, **expected: int | float | str) -> None:
    for column, value in expected.items():
        text = f"{value:.9f}" if isinstance(value, float) else str(value)
        if row[column] != text:
            raise ValueError(f"Expected {column}={text} in {row}")


def check_gaps(trial: Row, gaps: Iterator[Row]) -> None:
    elapsed = 0
    for index, position in enumerate(POSITIONS, start=1):
        gap = next(gaps, None)
        if gap is None:
            raise ValueError(f"Missing gap {index} for {trial}")
        check(
            gap,
            study=trial["study"],
            job=trial["job"],
            block=trial["block"],
            arm=trial["arm"],
            gap=index,
            prior_positions=position,
            useful_bytes=MATRIX_BYTES + KV_BYTES * position,
        )
        duration = int(gap["elapsed_ns"])
        if duration <= 0:
            raise ValueError(f"Invalid gap {gap}")
        elapsed += duration
    check(trial, decode_ns=elapsed, request_ns=int(trial["first_ns"]) + elapsed)


def trial_times() -> TrialTimes:
    gaps = rows("gaps")
    times: TrialTimes = defaultdict(list)
    trials = list(rows("trials"))
    for trial in trials:
        study, arm = trial["study"], trial["arm"]
        check(trial, block=len(times[study, arm, "decode"]))
        check_gaps(trial, gaps)
        for clock in CLOCKS:
            times[study, arm, clock].append(int(trial[f"{clock}_ns"]))
    if next(gaps, None) or len(times) != 176 or len(trials) != 520:
        raise ValueError("Incomplete or extra trials, clocks or gaps")
    return times


def check_summary(summary: Row, durations: list[int]) -> None:
    count = len(durations)
    clock = summary["clock"]
    tokens = 127 if clock in DECODE_CLOCKS else 128
    matrices = tokens * MATRIX_BYTES
    useful = matrices + KV_BYTES * sum(POSITIONS)
    total = sum(durations)
    check(
        summary,
        total_ns=total,
        pooled_tps=tokens * 1e9 * count / total,
        median_tps=median(tokens * 1e9 / ns for ns in durations),
        pooled_GBs=useful * count / total,
        median_GBs=median(useful / ns for ns in durations),
        min_GBs=useful / max(durations),
        above200=sum(useful > 200 * ns for ns in durations),
        matrix_only_GBs=matrices * count / total,
        min_matrix_only_GBs=matrices / max(durations),
        median_s=median(durations) / 1e9,
    )


def check_pairs(paired: Row, durations: list[int], reference: list[int]) -> None:
    ratios = [ns / ref for ns, ref in zip(durations, reference, strict=True)]
    check(
        paired,
        reference="replay_pair",
        pooled_ratio=sum(durations) / sum(reference),
        median_ratio=median(ratios),
        faster_than_pair=sum(ratio < 1 for ratio in ratios),
    )


def verify() -> None:
    times = trial_times()
    for key, summary, paired in zip(times, rows("summary"), rows("paired"), strict=True):
        study, arm, clock = key
        durations = times[key]
        count = len(durations)
        if count != BLOCKS[study] or min(durations) <= 0:
            raise ValueError(f"Invalid blocks for {key}")
        for row in (summary, paired):
            check(row, study=study, arm=arm, clock=clock, n=count)
        check_summary(summary, durations)
        reference = times[study, "replay_pair", clock]
        check_pairs(paired, durations, reference)
    print("Verified 520 trials, 66,040 gaps, 176 summaries and 176 paired comparisons.")


if __name__ == "__main__":
    verify()
