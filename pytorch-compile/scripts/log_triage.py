#!/usr/bin/env python3
"""Triage TORCH_LOGS stderr output.

Groups graph breaks by torch's graph-break ID (else by reason), recompiles by guard
text, flags recompile-limit hits and CUDA-graph errors, and times recompile bursts.

    python3 log_triage.py run.err
    python3 log_triage.py run.err --recompiles
    cat run.err | python3 log_triage.py -
    python3 log_triage.py run.err --json

--json: graph-break keys are IDs ("GB4818") when the log has them, else the normalized
reason; graph_break_reasons maps each key to its reason text. Burst start/end are
"MM-DD HH:MM:SS.ffffff" strings (the log has no year) and seconds is their difference.

Stdlib only. Exits 2 if a log file does not exist; otherwise never raises on malformed input and exits 0.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

# The reason label after the anchor: "Reason:" in torch 2.6, "Graph Break Reason:" in 2.10 and later.
RE_BREAK_REASON = re.compile(r"(?:Graph Break )?Reason:\s*(.*)")
# torch/_dynamo/graph_break_registry.json maps these IDs to their Gb_type text. Unused, since the log prints
# that text too; read it if the log ever stops giving a clean reason.
# Only the docs URL (.../gb/gb4818.html): a bare "gb4818" can be in any path in the traceback.
RE_BREAK_GB_ID = re.compile(r"/gb/gb(\d{4})\.html")
# glog prefix, e.g. "[rank0]:V0723 16:46:20.737000 12345 torch/_dynamo/guards.py:2] [0/1] [__recompiles] ".
# Every line of one multi-line log message repeats the same header (level, time, thread, file:line).
RE_LOG_PREFIX = re.compile(
    r"^.*?\b(?P<header>[A-Z](?P<mmdd>\d{4})\s+(?P<time>[\d:.]+)\s+\d+\s+\S+\])\s(?:\[[^\]]*\]\s?)*"
)

# noise stripped before grouping "the same reason" together
RE_ADDR = re.compile(r"0x[0-9a-fA-F]+")
RE_SHAPE = re.compile(r"\[[\d,\s]+\]")

# a break's lines, and a recompile's guard lines, end within this many lines of the anchor
RECORD_MAX_LINES = 40


class Hint(NamedTuple):
    """Maps a cause in the log to this skill's fix (SKB-N, RC-N in references/fix-patterns.md)."""

    pattern: str                         # regex on the reason or guard text
    hint: str
    gb_ids: tuple[str, ...] = ()           # torch graph-break IDs, matched before the pattern


# Graph-break IDs checked against torch 2.15's graph_break_registry.json.
# Patterns cover torch 2.6 wording too, which has no IDs.
FIX_HINTS = [
    Hint(r"returned non-Tensor", "SKB-1 (cache the device/capability query in __init__)", ("GB0208",)),
    Hint(r"nonzero|Dynamic shape operator", "SKB-2 (dense mask + torch.where)", ("GB0036", "GB0037")),
    Hint(r"Data-dependent (branching|jump)", "SKB-3 (delete the compute-skipping branch)", ("GB0035", "GB0170")),
    Hint(r"NestedUserFunctionVariable|call_id", "SKB-4 (stable callable identity)", ("GB0141", "GB0176", "GB0191")),
    # GB0150 is any hasattr: torch 2.6 names __get__ in the reason, 2.10+ in the debug context
    Hint(r"UserDefinedClassVariable(\(.*?\))?,? __get__", "SKB-4 step 2 (@torch.compiler.disable)"),
    Hint(
        r"marked as skipped|disable\(\)`?d function|disable\(\) wrapped function",
        "SKB-5 (usually correct as-is)",
        ("GB0007", "GB0008", "GB0009", "GB0098"),
    ),
    Hint(
        r"no traceable __call__|UserDefinedObjectVariable\(\w+\) __call__",
        "SKB-7 (wrap the external call as a custom op)",
        ("GB4818",),
    ),
    Hint(r"assert_size_stride", "SKB-7 (the op's fake/meta kernel is wrong)"),
    Hint(r"\.item\b|\.cpu\(\)|graph_break.*sync", "SKB-6 (hoist the host-device sync)", ("GB0124",)),
]

GUARD_HINTS = [
    Hint(r"rank mismatch", "RC-2 (emit a constant rank)"),
    Hint(r"_buffers\[", "RC-3 (pre-warm the lazily grown buffer)"),
    Hint(r"size mismatch", "RC-1 / RC-5 (pad the width, or bucket the shape stream)"),
    Hint(r"dtype mismatch", "make the cast unconditional"),
    Hint(r"requires_grad", "expected at an eval/train switch"),
    Hint(r"check_obj_id", "SKB-4 (a fresh object per call)"),
    Hint(r"==\s*-?\d+\s*$", "RC-4 (quantize the Python int)"),
]


def find_hint(table: list[Hint], text: str, gb_id: str | None = None) -> str | None:
    """The first hint whose graph-break IDs include gb_id, else the first whose pattern matches text."""
    for entry in table:
        if gb_id in entry.gb_ids:
            return entry.hint
    for entry in table:
        if re.search(entry.pattern, text, re.I):
            return entry.hint
    return None


def norm_reason(text: str) -> str:
    text = RE_ADDR.sub("0xADDR", text)
    text = RE_SHAPE.sub("[...]", text)
    return " ".join(text.split())


def message(line: str) -> str:
    """A log line without its TORCH_LOGS prefix."""
    return RE_LOG_PREFIX.sub("", line, count=1).strip()


def log_header(line: str) -> str | None:
    """The glog header of a line, the same on every line of one log message; None if it has none."""
    prefix = RE_LOG_PREFIX.match(line)
    return prefix["header"] if prefix else None


def bursts(times: list[datetime], gap: float = 30.0) -> Iterator[tuple[datetime, datetime, int]]:
    """Group event timestamps into contiguous bursts separated by >gap seconds."""
    if not times:
        return
    ordered = sorted(times)
    start = ordered[0]
    prev = ordered[0]
    count = 1
    for time in ordered[1:]:
        if (time - prev).total_seconds() > gap:
            yield start, prev, count
            start = time
            count = 1
        else:
            count += 1
        prev = time
    yield start, prev, count


def read_lines(path: Path) -> list[str]:
    """The lines of a file, '-' for stdin, transparently gunzipping. [] if unreadable."""
    try:
        if str(path) == "-":
            data = sys.stdin.buffer.read()
        else:
            data = path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as error:  # unreadable, permissions, bad or truncated gzip
        logger.warning(f"could not read {path}: {error}")
        return []
    return data.decode("utf-8", errors="replace").splitlines()


@dataclass(frozen=True)
class GraphBreak:
    """One graph break as the log reports it."""

    site: str             # "model.py:42"
    gb_id: str | None     # torch's graph-break ID, "GB4818"; None before torch 2.10
    reason: str
    context: str = ""     # torch's "Developer debug context" (2.10+): the cause, never advice

    @property
    def key(self) -> str:
        """Breaks with the same key are counted together."""
        return self.gb_id or norm_reason(self.reason)


def text_reason(record: list[str], anchor_end: int) -> str | None:
    """The reason text after the RE_BREAK_REASON label in a break's record.

    It is the first non-blank text after the label that is not a header ending in ':'. Newer torch prints a
    generic header on the label line and the specific reason below it.
    """
    texts = [record[0][anchor_end:]]
    texts.extend(message(line) for line in record[1:])
    for label_idx, text in enumerate(texts):
        label = RE_BREAK_REASON.search(text)
        if not label:
            continue
        for candidate in [label.group(1)] + texts[label_idx + 1:]:
            candidate = candidate.strip()
            if candidate and not candidate.endswith(":"):
                return candidate
        return label.group(1).strip()
    return None


def parse_break(record: list[str], anchor: re.Match[str]) -> GraphBreak:
    """The GraphBreak in a record: its anchor line and the lines up to the next break."""
    id_match = RE_BREAK_GB_ID.search("\n".join(record))
    context_lines = [
        message(line)
        for line in record[1:]
        if message(line).startswith("Developer debug context:")
    ]
    return GraphBreak(
        site=f"{Path(anchor.group(1)).name}:{anchor.group(2)}",
        gb_id=f"GB{id_match.group(1)}" if id_match else None,
        reason=text_reason(record, anchor.end()) or "(reason not captured)",
        context=" ".join(context_lines),
    )


class Report:
    """Everything found in the logs, tallied."""

    RE_INT = re.compile(r"\b\d+\b")

    def __init__(self) -> None:
        self.breaks = Counter()          # GraphBreak.key -> count
        self.break_sites = defaultdict(set)
        self.break_examples = {}         # GraphBreak.key -> its first GraphBreak
        self.break_hints = defaultdict(list)  # GraphBreak.key -> fixes matched by any of its breaks

        self.guards = Counter()          # normalized guard -> count
        self.guard_examples = {}
        self.recompile_fns = Counter()   # recompiled function -> count
        self.recompile_times = []
        self.frame_slots = defaultdict(int)

        self.limit_hits = []
        self.cudagraph_overwrite = 0
        self.cudagraph_empty = 0
        self.unparsed_lines = 0          # lines whose parsing raised; > 0 means a parser bug

    @property
    def break_events(self) -> int:
        return sum(self.breaks.values())

    @property
    def recompile_events(self) -> int:
        return sum(self.recompile_fns.values())

    @property
    def saw_any_anchor(self) -> bool:
        return bool(
            self.break_events or self.recompile_events or self.limit_hits or self.cudagraph_overwrite
            or self.cudagraph_empty
        )

    def add_break(self, gb: GraphBreak) -> None:
        self.breaks[gb.key] += 1
        if gb.site:
            self.break_sites[gb.key].add(gb.site)
        self.break_examples.setdefault(gb.key, gb)
        # per break, not per group: one ID (GB0150, any hasattr) can hold breaks with different fixes
        hint = find_hint(FIX_HINTS, f"{gb.reason} {gb.context}", gb.gb_id)
        if hint and hint not in self.break_hints[gb.key]:
            self.break_hints[gb.key].append(hint)

    def add_guard(self, guard: str) -> None:
        # numbers out, so one guard failing on many values or object ids is one row
        key = RE_ADDR.sub("0xADDR", guard)
        key = self.RE_INT.sub("N", key)
        key = " ".join(key.split())
        self.guards[key] += 1
        self.guard_examples.setdefault(key, guard)

    def note_slot(self, frame: int, slot: int) -> None:
        self.frame_slots[frame] = max(self.frame_slots[frame], slot)

    def to_json(self) -> dict:
        return {
            "graph_break_events": self.break_events,
            "graph_breaks": dict(self.breaks),
            "graph_break_sites": {key: sorted(sites) for key, sites in self.break_sites.items()},
            "graph_break_reasons": {key: gb.reason for key, gb in self.break_examples.items()},
            "recompile_events": self.recompile_events,
            "guards": dict(self.guards),
            "guard_examples": self.guard_examples,
            "bursts": [
                {
                    "start": f"{start:%m-%d %H:%M:%S.%f}",
                    "end": f"{end:%m-%d %H:%M:%S.%f}",
                    "events": count,
                    "seconds": (end - start).total_seconds(),
                }
                for start, end, count in bursts(self.recompile_times)
            ],
            "frame_slots": dict(self.frame_slots),
            "limit_hits": self.limit_hits,
            "cudagraph_overwrite": self.cudagraph_overwrite,
            "cudagraph_empty": self.cudagraph_empty,
            "saw_any_anchor": self.saw_any_anchor,
            "unparsed_lines": self.unparsed_lines,
        }


class LogParser:
    """Parses one log file into a Report."""

    RE_BREAK_SITE = re.compile(r"Graph break in user code at (.+?):(\d+)")
    RE_SKIPPED = re.compile(r"Attempted to inline function marked as skipped")

    RE_RECOMPILE = re.compile(r"Recompiling function (\S+)")
    # "- 0/1: <guard>": the slot is an older cache entry, lower than the line's own [frame/slot]
    RE_GUARD = re.compile(r"^\s*-\s*(?:\[?\d+/\d+\]?:?\s*)?(.+?)\s*$")
    RE_TRIGGERED = re.compile(r"triggered by the following guard failure")
    RE_GUARD_SOURCE = re.compile(r"\s+#.*$")  # "n == 0   # return x * n  # model.py:3": the source comment
    RE_SLOT = re.compile(r"\[(\d+)/(\d+)\]")

    RE_LIMIT = re.compile(r"hit config\.(cache_size_limit|recompile_limit)\s*\((\d+)\)")
    RE_LAST_REASON = re.compile(r"last reason:\s*(.+)")

    RE_CUDAGRAPH_OVERWRITE = re.compile(r"accessing tensor output of CUDAGraphs that has been overwritten")
    RE_CUDAGRAPH_EMPTY = re.compile(r"The CUDA Graph is empty")

    def __init__(self, lines: list[str], report: Report) -> None:
        self.lines = lines
        self.report = report
        self.break_record_end = 0  # lines before this belong to an already parsed break

    def run(self) -> None:
        for line_idx, line in enumerate(self.lines):
            try:
                self._parse_line(line_idx, line)
            except Exception:  # a single malformed line never kills the report
                self.report.unparsed_lines += 1

    def _record(self, line_idx: int) -> list[str]:
        """The break message starting at lines[line_idx]: the lines after it with the same glog header."""
        header = log_header(self.lines[line_idx])
        end = line_idx + 1
        limit = min(line_idx + RECORD_MAX_LINES, len(self.lines))
        while (
            end < limit
            and log_header(self.lines[end]) == header
            and not self.RE_BREAK_SITE.search(self.lines[end])
        ):
            end += 1
        return self.lines[line_idx:end]

    def _parse_line(self, line_idx: int, line: str) -> None:
        report = self.report
        for slot in self.RE_SLOT.finditer(line):
            report.note_slot(int(slot.group(1)), int(slot.group(2)))

        site = self.RE_BREAK_SITE.search(line)
        if site:
            record = self._record(line_idx)
            self.break_record_end = line_idx + len(record)
            report.add_break(parse_break(record, site))
            return

        # a skip outside any break record; inside one, the break already counted it
        if line_idx >= self.break_record_end and self.RE_SKIPPED.search(line):
            report.add_break(GraphBreak(site="", gb_id=None, reason=self.RE_SKIPPED.pattern))
            return

        recompile = self.RE_RECOMPILE.search(line)
        if recompile:
            self._parse_recompile(line_idx, line, recompile)
            return

        limit = self.RE_LIMIT.search(line)
        if limit:
            last = ""
            for nxt in self.lines[line_idx:line_idx + 6]:
                last_reason = self.RE_LAST_REASON.search(nxt)
                if last_reason:
                    last = last_reason.group(1).strip()
                    break
            report.limit_hits.append((limit.group(1), limit.group(2), last))
            return

        if self.RE_CUDAGRAPH_OVERWRITE.search(line):
            report.cudagraph_overwrite += 1
        if self.RE_CUDAGRAPH_EMPTY.search(line):
            report.cudagraph_empty += 1

    def _parse_recompile(self, line_idx: int, line: str, anchor: re.Match[str]) -> None:
        report = self.report
        report.recompile_fns[anchor.group(1)] += 1
        prefix = RE_LOG_PREFIX.match(line)
        if prefix:
            # The log has no year. 2000 is a leap stand-in so Feb 29 parses; a burst across
            # New Year, or Feb 28 -> Mar 1 of a non-leap year, splits in two.
            stamp = f"2000{prefix['mmdd']} {prefix['time']}"
            try:
                report.recompile_times.append(datetime.strptime(stamp, "%Y%m%d %H:%M:%S.%f"))
            except ValueError:  # not a real date or time: still read the guards
                pass
        # guard lines follow "triggered by the following guard failure(s):"
        started = False
        for nxt in self.lines[line_idx + 1:line_idx + RECORD_MAX_LINES]:
            if self.RE_TRIGGERED.search(nxt):
                started = True
                continue
            if self.RE_RECOMPILE.search(nxt) or self.RE_BREAK_SITE.search(nxt):
                break
            if not started:
                continue
            text = message(nxt)
            if text == "" or "User stack trace" in text:  # the guard list has ended
                break
            guard_line = self.RE_GUARD.match(text)
            if not guard_line or text.startswith("--"):
                continue
            guard = self.RE_GUARD_SOURCE.sub("", guard_line.group(1)).strip()
            if len(guard) < 4:
                continue
            report.add_guard(guard)


def parse(paths: list[Path]) -> Report:
    report = Report()
    for path in paths:
        LogParser(read_lines(path), report).run()
    return report


def emit(report: Report, show_breaks: bool, show_recompiles: bool, by_site: bool) -> None:
    if report.unparsed_lines:
        logger.warning(f"{report.unparsed_lines} line(s) could not be parsed; counts may be low.")

    if not report.saw_any_anchor:
        print("== No Dynamo log lines found")
        print("  [warn] no graph-break, recompile, or limit anchors of any kind.")
        print("         This proves nothing unless TORCH_LOGS was set in the")
        print("         process that wrote this file. See SKILL.md section 0.")
        print('         Try: TORCH_LOGS="graph_breaks,recompiles" ... 2> run.err')
        return

    recompile_bursts = list(bursts(report.recompile_times))

    if show_breaks:
        print(
            f"== Graph breaks: {report.break_events} events, "
            f"{len(report.breaks)} distinct reasons, "
            f"{len(set().union(*report.break_sites.values())) if report.break_sites else 0} sites"
        )
        if not report.breaks:
            print("  none")
        hints = []
        for key, count in report.breaks.most_common():
            sites = sorted(report.break_sites.get(key, []))
            shown = ",".join(sites[:3]) + ("..." if len(sites) > 3 else "")
            example = report.break_examples[key]
            label = norm_reason(example.reason)
            gb_id = f" {example.gb_id}" if example.gb_id else ""
            print(f"  {count:5d}  {label[:66]:<66}  {shown}{gb_id}")
            for hint in report.break_hints.get(key, []):
                if hint not in hints:
                    hints.append(hint)
        for hint in hints:
            print(f"  -> references/fix-patterns.md {hint}")
        if by_site:
            print("  by site:")
            per_site = Counter()
            for key, sites in report.break_sites.items():
                for site in sites:
                    per_site[site] += report.breaks[key]
            for site, count in per_site.most_common(20):
                print(f"    {count:5d}  {site}")
        print()

    if show_recompiles:
        print(
            f"== Recompiles: {report.recompile_events} events, "
            f"{len(report.guards)} distinct guards, {len(recompile_bursts)} burst(s)"
        )
        if not report.guards and report.recompile_events:
            print("  (no guard text captured -- try TORCH_LOGS=recompiles_verbose)")
        hints = []
        for key, count in report.guards.most_common():
            print(f"  {count:5d}  {key[:70]}")
            example = report.guard_examples.get(key, "")
            if example and example != key:
                print(f"         e.g. {example[:78]}")
            hint = find_hint(GUARD_HINTS, example or key)
            if hint and hint not in hints:
                hints.append(hint)
        for hint in hints:
            print(f"  -> {hint}")
        for start, end, count in recompile_bursts:
            print(
                f"  burst: {start:%H:%M:%S} -> {end:%H:%M:%S}"
                f"  ({(end - start).total_seconds():.1f} s, {count} events)"
            )
        if report.recompile_fns:
            top = ", ".join(f"{fn}({count})" for fn, count in report.recompile_fns.most_common(5))
            print(f"  frames: {top}")
        print()

    if report.frame_slots:
        top = max(report.frame_slots.values())
        slots = "  ".join(f"{frame}->{slot}" for frame, slot in sorted(report.frame_slots.items())[:12])
        print(f"== Cache slots (frame -> highest slot seen)\n  {slots}")
        if top >= 7:
            print(f"  [warn] max slot {top} is at or near the default limit of 8.")
            print("         Exceeding it silently falls back to EAGER for that frame.")
        else:
            print(f"  [ok] max slot {top}, under the default recompile limit of 8.")
        print()

    if report.limit_hits:
        print(f"== Recompile limit: HIT {len(report.limit_hits)} time(s)")
        print("  [warn] that frame has SILENTLY fallen back to eager. Perf cliff,")
        print("         not a crash. See references/recompiles.md section 3.")
        for name, val, last in report.limit_hits[:5]:
            print(f"    config.{name} ({val})   last reason: {last[:60]}")
        print()

    if report.cudagraph_overwrite or report.cudagraph_empty:
        print("== CUDA graph errors")
        if report.cudagraph_overwrite:
            print(f"  {report.cudagraph_overwrite}x output buffer overwritten -> RC-6 (.clone())")
        if report.cudagraph_empty:
            print(f"  {report.cudagraph_empty}x 'The CUDA Graph is empty' -> degenerate capture")
        print()

    print("== Verdict")
    if report.limit_hits:
        print("  Recompile limit hit: some frame is running EAGER. Fix that first.")
        print("  -> references/recompiles.md section 3")
    elif len(recompile_bursts) > 1:
        print(f"  {len(recompile_bursts)} separate recompile bursts: shapes are still specializing.")
        print("  Read the guard text above, then the decoder table.")
        print("  -> references/recompiles.md section 2")
    elif report.recompile_events and len(recompile_bursts) == 1:
        print("  One recompile burst, then quiet: automatic dynamic shapes promoted")
        print("  on the first shape transition. Expected, and a one-time cost.")
        print("  -> references/recompiles.md section 1")
    elif report.recompile_events:
        print(f"  {report.recompile_events} recompiles, no usable timestamps to group them.")
        print("  Read the guard text above against the decoder table.")
        print("  -> references/recompiles.md section 2")
    elif report.break_events:
        print("  Graph breaks only, no recompiles. Rank them by what they fragment")
        print("  before fixing -- an already-eager boundary costs ~nothing.")
        print("  -> references/graph-breaks.md section 4")
    else:
        print("  Logs present, nothing flagged. If a step is still slow, it is not")
        print("  Dynamo -- try TORCH_TRACE + scripts/trace_summary.py, or profile.")


def parse_args() -> argparse.Namespace:
    def to_path_type(arg: str) -> Path:
        """An existing file, or '-' for stdin."""
        if arg != "-" and (not Path(arg).exists() or Path(arg).is_dir()):  # exists() admits <(cmd) pipes
            raise argparse.ArgumentTypeError(f"not an existing file: {arg}")
        return Path(arg)

    arg_parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    arg_parser.add_argument("logfile", nargs="+", type=to_path_type, help="stderr log file(s), or - for stdin")
    arg_parser.add_argument("--breaks", action="store_true", help="graph breaks only")
    arg_parser.add_argument("--recompiles", action="store_true", help="recompiles only")
    arg_parser.add_argument("--by-site", action="store_true", help="also group breaks by site")
    arg_parser.add_argument("--json", action="store_true", help="emit JSON instead")
    return arg_parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(format="[%(levelname)s] %(message)s", stream=sys.stderr)
    report = parse(args.logfile)

    if args.json:
        print(json.dumps(report.to_json(), indent=2))
        return 0

    both = not (args.breaks or args.recompiles)
    emit(report, args.breaks or both, args.recompiles or both, args.by_site)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
