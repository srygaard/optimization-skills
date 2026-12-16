#!/usr/bin/env python3
"""Summarize a TORCH_TRACE structured log: where compile time actually goes.

    TORCH_TRACE=/abs/dir python train.py
    python3 trace_summary.py /abs/dir
    python3 trace_summary.py /abs/dir --tlparse out/ --top-kernels 15

Prints the phase table, per-compile-id graph size and IR blowup, guard counts,
restarts, the top Triton kernels by compile time, and a verdict naming the next
reference section.

Stdlib only. Field names differ across PyTorch versions: anything missing prints
as n/a rather than raising. Always exits 0.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import re
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BOOKKEEPING = {
    "rank", "frame_id", "frame_compile_id", "attempt", "compile_id",
    "compiled_autograd_id", "has_payload", "timestamp", "pathname", "lineno",
    "thread", "training_ir", "describe_source",
}

METRIC_KEYS = [
    "graph_op_count", "graph_node_count", "graph_input_count", "ir_count",
    "guard_count", "shape_env_guard_count", "cache_size",
    "accumulated_cache_size", "entire_frame_compile_time_s",
    "backend_compile_time_s", "inductor_compile_time_s", "code_gen_time_s",
    "dynamo_time_before_restart_s", "restart_reasons", "has_guarded_code",
    "fail_type", "fail_reason", "specialize_float", "tensorify_float_attempt",
    "tensorify_float_success", "structured_logging_overhead_s",
    "triton_kernel_compile_times_us", "co_name", "frame_key", "is_forward",
]

# torch >= 2.14 prefixes each metadata line with a glog header:
# `V1124 14:11:14.095000 3815663 torch/_dynamo/utils.py:2363] {...}`
GLOG_PREFIX = re.compile(r"^[VIWEC]\d{4} [\d:.]+ +\d+ \S+\] ")


def find_trace_files(target: str, rank: int | None = None) -> list[Path]:
    """The trace file itself, or the chosen rank's files in a TORCH_TRACE dir (rank 0 by default)."""
    target_path = Path(target)
    if target_path.is_file():
        return [target_path]
    if not target_path.is_dir():
        return []
    hits = [
        path
        for path in sorted(target_path.iterdir())
        if "torch_trace" in path.name or path.name.endswith((".log", ".log.gz"))
    ]
    if rank is not None:
        picked = [hit for hit in hits if f"rank_{rank}" in hit.name]
        if picked:
            return picked
    rank_zero = [hit for hit in hits if "rank_0" in hit.name]
    return rank_zero or hits[:1]


def read_lines(path: Path) -> list[str]:
    """The lines of a file, transparently gunzipping. [] if unreadable."""
    try:
        data = path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as error:  # unreadable, permissions, bad or truncated gzip
        logger.warning(f"could not read {path}: {error}")
        return []
    stream = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace")
    return [line.rstrip("\n") for line in stream]


def parse_meta(line: str) -> dict | None:
    """The JSON object on a metadata line (glog prefix optional), else None."""
    text = GLOG_PREFIX.sub("", line, count=1).lstrip()
    if not text.startswith("{"):
        return None
    try:
        return json.loads(text)                # starts with "{", so a dict when it parses
    except (ValueError, RecursionError):  # not JSON, or too deeply nested
        return None


def parse_records(lines: list[str]) -> Iterator[tuple[dict, str | None]]:
    """Yield (meta, payload_text). A metadata line is a line parsing as a JSON
    object; if it has has_payload, the payload is the indented run that follows."""
    line_idx = 0
    while line_idx < len(lines):
        meta = parse_meta(lines[line_idx])
        line_idx += 1
        if meta is None:
            continue
        payload = None
        if meta.get("has_payload"):
            payload_lines = []
            while line_idx < len(lines):
                line = lines[line_idx]
                if parse_meta(line) is not None:
                    break
                if line and not line.startswith(("\t", "    ")):
                    break
                payload_lines.append(line[1:] if line.startswith("\t") else line[4:])
                line_idx += 1
            payload = "\n".join(payload_lines)
        yield meta, payload


def kind_of(meta: dict) -> str | None:
    """The record's kind: its first key that is not bookkeeping."""
    for key in meta:
        if key not in BOOKKEEPING:
            return key
    return None


def compile_id(meta: dict) -> str:
    frame = meta.get("frame_id")
    frame_compile = meta.get("frame_compile_id")
    if frame is None and frame_compile is None:
        return meta.get("compile_id") or "-"
    return f"{frame}/{frame_compile}"


@dataclass
class Problem:
    """One kind of bad input, counted so it is reported once."""

    first_error: str
    count: int = 0


@dataclass
class PhaseTotal:
    """Time and event count for one chromium phase name."""

    seconds: float = 0.0
    count: int = 0

    def add(self, seconds: float) -> None:
        self.seconds += seconds
        self.count += 1


class Trace:
    """Everything found in the trace files, tallied."""

    def __init__(self) -> None:
        self.records = 0
        self.metrics = defaultdict(dict)                    # compile_id -> dict
        self.phases = defaultdict(PhaseTotal)               # name -> PhaseTotal
        self.open_events = defaultdict(list)
        self.attempts = 0
        self.overhead = None
        self.kernels = Counter()                            # name -> seconds
        self.compile_ids = set()
        self.problems = {}                                  # message -> Problem

    def note_problem(self, message: str, error: Exception) -> None:
        """Counted, then reported once by main, so bad input cannot flood stderr."""
        problem = self.problems.setdefault(message, Problem(f"{type(error).__name__}: {error}"))
        problem.count += 1

    def record_body(self, meta: dict, kind: str, payload: str | None) -> Any:
        """Record content. The inline value is usually an empty placeholder ({}) with
        the real content in the payload, so a non-empty inline value wins and an empty
        one falls through."""
        inline = meta.get(kind)
        if isinstance(inline, (dict, list)) and inline:
            return inline
        if payload:
            try:
                return json.loads(payload)
            except (ValueError, RecursionError) as error:  # bad or too deeply nested JSON
                self.note_problem(f"skipped unparseable {kind} payload", error)
        return inline if isinstance(inline, (dict, list)) else None

    def add_chromium(self, event: dict) -> None:
        try:
            name = event.get("name")
            phase = event.get("ph")
            if not name:
                return
            if phase == "X" and event.get("dur") is not None:
                seconds = float(event["dur"]) / 1e6  # before indexing, so a bad dur adds no empty phase
                self.phases[name].add(seconds)
            elif phase == "B":
                self.open_events[(name, event.get("pid"), event.get("tid"))].append(float(event["ts"]))
            elif phase == "E":
                end = float(event["ts"])          # before the pop, so a bad end keeps its begin
                stack = self.open_events.get((name, event.get("pid"), event.get("tid")))
                if stack:
                    start = stack.pop()
                    self.phases[name].add((end - start) / 1e6)
        except (KeyError, TypeError, ValueError, OverflowError) as error:  # missing, bad or unhashable fields
            self.note_problem("skipped malformed chromium event", error)

    def add_metrics(self, cid: str, body: Any) -> None:
        if not isinstance(body, dict):
            return
        row = self.metrics[cid]
        for key in METRIC_KEYS:
            if key in body and body[key] is not None:
                row[key] = body[key]
        if "structured_logging_overhead_s" in body:
            self.overhead = body["structured_logging_overhead_s"]
        kernel_times = body.get("triton_kernel_compile_times_us")
        if not isinstance(kernel_times, dict):
            return
        for name, micros in kernel_times.items():
            try:
                seconds = float(micros) / 1e6
            except (TypeError, ValueError, OverflowError):
                continue
            self.kernels[name] += seconds

    def ingest(self, path: Path) -> None:
        warned_attempt = False
        for meta, payload in parse_records(read_lines(path)):
            self.records += 1
            kind = kind_of(meta)
            if kind is None:
                continue
            cid = compile_id(meta)
            if meta.get("frame_compile_id") is not None:
                self.compile_ids.add(cid)
            if meta.get("attempt"):
                try:
                    self.attempts = max(self.attempts, int(meta["attempt"]) + 1)
                except (TypeError, ValueError, OverflowError):  # OverflowError: JSON Infinity
                    if not warned_attempt:
                        logger.warning(f"non-integer attempt {meta['attempt']!r} in {path}; skipped")
                        warned_attempt = True

            if kind in ("compilation_metrics", "bwd_compilation_metrics"):
                self.add_metrics(cid, self.record_body(meta, kind, payload))
            elif kind == "chromium_event":
                body = self.record_body(meta, kind, payload)
                events = body if isinstance(body, list) else [body]
                for event in events:
                    if isinstance(event, dict):
                        self.add_chromium(event)

    def replace_phases(self, events: list[dict]) -> None:
        self.phases.clear()
        self.open_events.clear()
        for event in events:
            self.add_chromium(event)


def read_tlparse_events(tlparse_dir: str) -> list[dict]:
    """The chromium events in a tlparse output dir. Raises ValueError naming the problem."""
    path = Path(tlparse_dir) / "chromium_events.json"
    try:
        events = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if isinstance(events, dict):
        events = events.get("traceEvents")                    # Chrome trace object form
    if not isinstance(events, list):
        raise ValueError(f"{path} holds no list of events")
    return [
        event
        for event in events
        if isinstance(event, dict)
    ]


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, list):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def emit(trace: Trace, top_kernels: int) -> None:
    print("== TORCH_TRACE summary")
    print(
        f"   records {trace.records:,}   compile ids {len(trace.compile_ids)}"
        f"   attempts {trace.attempts or 1}"
        f"   logging overhead {fmt(trace.overhead, 2)} s"
    )
    if trace.overhead:
        print("   [note] tracing overhead is real; a traced run is not comparable")
        print("          to an untraced baseline.")
    print()

    code_gen = trace.phases.get("code_gen", PhaseTotal()).seconds
    async_wait = trace.phases.get("async_compile.wait", PhaseTotal()).seconds
    wait_share = async_wait / code_gen if code_gen > 0 else 0.0

    rows = sorted(trace.phases.items(), key=lambda item: -item[1].seconds)
    print("== Phases (attribution, NOT a partition -- they overlap and do not sum)")
    if not rows:
        print("  no chromium_event records found (try --tlparse <dir>)")
    else:
        print(f"  {'phase':<46}{'total_s':>10}{'n':>7}")
        for name, total in rows[:14]:
            print(f"  {name[:46]:<46}{total.seconds:>10.1f}{total.count:>7}")
        if wait_share:
            print(f"  [note] async_compile.wait / code_gen = {100.0 * wait_share:.0f}%")
            if wait_share >= 0.8:
                print("         -> TRITON-KERNEL-COMPILE bound. No Dynamo or Inductor")
                print("            config flag reaches this, and more compile workers")
                print("            will not help. Find the kernel (below).")
            else:
                print("         -> CODEGEN bound (IR size). Config levers can help;")
                print("            see references/compile-time.md sections 3-4.")
    print()

    print("== Graph size and blowup, per compile id")
    print(f"  {'compile_id':<12}{'fn':<22}{'ops':>8}{'nodes':>8}{'ir':>10}{'blowup':>9}{'inputs':>8}")
    worst_blowup = 0.0
    for cid, metrics in sorted(trace.metrics.items()):
        ops = metrics.get("graph_op_count")
        ir = metrics.get("ir_count")
        ratio = ir / ops if (ops and ir) else None
        blowup = f"{ratio:.1f}x" if ratio else "n/a"
        worst_blowup = max(worst_blowup, ratio or 0.0)
        print(
            f"  {cid:<12}{str(metrics.get('co_name', '-'))[:22]:<22}"
            f"{fmt(ops):>8}{fmt(metrics.get('graph_node_count')):>8}"
            f"{fmt(ir):>10}{blowup:>9}{fmt(metrics.get('graph_input_count')):>8}"
        )
    if not trace.metrics:
        print("  no compilation_metrics records found")
    if worst_blowup:
        print(f"  [note] blowup = ir_count / graph_op_count; worst {worst_blowup:.1f}x.")
        if worst_blowup > 20:
            print("         Above ~20x is worth attacking when codegen dominates.")
    print()

    print("== Guards")
    print(f"  {'compile_id':<12}{'guards':>9}{'shape_env':>11}{'cache_size':>12}{'guarded':>9}")
    for cid, metrics in sorted(trace.metrics.items()):
        print(
            f"  {cid:<12}{fmt(metrics.get('guard_count')):>9}"
            f"{fmt(metrics.get('shape_env_guard_count')):>11}"
            f"{fmt(metrics.get('cache_size')):>12}{fmt(metrics.get('has_guarded_code')):>9}"
        )
    print("  [note] cache_size is that frame's occupied slot count vs the")
    print("         recompile limit (default 8). Exceeding it falls back to eager.")
    print()

    print("== Restarts and failures")
    any_restart = False
    for cid, metrics in sorted(trace.metrics.items()):
        restart_reasons = metrics.get("restart_reasons")
        before = metrics.get("dynamo_time_before_restart_s")
        total = metrics.get("entire_frame_compile_time_s")
        if restart_reasons:
            any_restart = True
            print(f"  {cid:<12} restart_reasons = {fmt(restart_reasons)}")
            if before and total:
                print(
                    f"  {'':<12} {before:.2f} s of {total:.2f} s discarded"
                    f" ({100.0 * before / total:.0f}%)"
                )
        if metrics.get("fail_type"):
            print(f"  [warn] {cid} failed: {metrics['fail_type']}: {str(metrics.get('fail_reason'))[:70]}")
    if not any_restart:
        print("  none")
    else:
        print("  [note] a non-empty restart_reasons means Dynamo traced and threw")
        print("         work away. Lever: torch._dynamo.config.specialize_float=True")
        print("         (CT-3) -- but identify which float first.")
    print()

    kernels_total = sum(trace.kernels.values())
    ranked_kernels = trace.kernels.most_common()
    top_share = ranked_kernels[0][1] / kernels_total if kernels_total else 0.0
    if trace.kernels:
        print(f"== Top Triton kernels by compile time ({len(trace.kernels)} kernels, {kernels_total:.1f} s)")
        print(f"  {'s':>9}{'share':>8}  kernel")
        for name, secs in ranked_kernels[:top_kernels]:
            print(f"  {secs:>9.1f}{100.0 * secs / kernels_total:>7.1f}%  {name[:64]}")
        if top_share > 0.5:
            print(f"  [note] one kernel is {100.0 * top_share:.1f}% of all Triton")
            print("         compilation. The aten ops in its fused name are the")
            print("         target -- sort/argsort/topk generate code that grows with")
            print("         length. See references/compile-time.md section 5 (CT-1/CT-2).")
        print()
    else:
        print("== Top Triton kernels: no triton_kernel_compile_times_us in this trace")
        print()

    coordinate_descent = max(
        (total.seconds for name, total in trace.phases.items() if "coordinate_descent" in name),
        default=0.0,
    )
    print("== Verdict")
    if top_share > 0.5:
        print("  One generated kernel dominates compilation. Take that work out")
        print("  of the model graph and compile it separately (CT-2).")
        print("  -> references/compile-time.md section 5")
    elif wait_share >= 0.8:
        print("  Triton-kernel-compile bound. Config flags will not help; generate")
        print("  less code (smaller IR, shorter top shape, CT-1/CT-2).")
        print("  -> references/compile-time.md sections 4-5")
    elif coordinate_descent and code_gen and coordinate_descent > 0.4 * code_gen:
        print("  Autotune search is a large share. Try coordinate_descent_tuning=False")
        print("  via list_mode_options + options= (CT-4). It is largely not cached,")
        print("  so it saves on warm runs too.")
        print("  -> references/mode-selection.md section 3")
    elif any_restart:
        print("  Dynamo is discarding and redoing work. Start with specialize_float")
        print("  (CT-3) after identifying which float triggers the restart.")
        print("  -> references/compile-time.md section 3")
    elif worst_blowup > 20:
        print(f"  IR blowup {worst_blowup:.0f}x with no restart and no dominant kernel:")
        print("  codegen bound by graph size. Reduce ops and graph inputs.")
        print("  -> references/compile-time.md section 4")
    else:
        print("  Nothing dominant in this trace. Confirm the slow step is actually")
        print("  compiling (scripts/log_triage.py on the same run's stderr) before")
        print("  attacking compile time at all.")


def parse_args() -> argparse.Namespace:
    arg_parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    arg_parser.add_argument("trace", nargs="+", help="TORCH_TRACE dir, log file, or .gz")
    arg_parser.add_argument("--tlparse", metavar="DIR", help="prefer this tlparse output dir")
    arg_parser.add_argument("--rank", type=int, help="pick this rank's trace file")
    arg_parser.add_argument("--top-kernels", type=int, default=10)
    arg_parser.add_argument("--json", action="store_true")
    return arg_parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(format="[%(levelname)s] %(message)s", stream=sys.stderr)

    paths = []
    for target in args.trace:
        found = find_trace_files(target, args.rank)
        if not found:
            logger.warning(f"no trace files under {target}")
        paths.extend(found)
    if not paths:
        print("No trace files found. Did you set TORCH_TRACE=/abs/dir?")
        return 0

    trace = Trace()
    for path in paths:
        trace.ingest(path)
    # tlparse phases replace in-trace ones (already merged across ranks)
    if args.tlparse:
        try:
            trace.replace_phases(read_tlparse_events(args.tlparse))
        except ValueError as error:
            logger.warning(f"{error}; using the trace's own phases")
    for message, problem in trace.problems.items():
        logger.warning(f"{message} ({problem.count}x; first: {problem.first_error})")

    if args.json:
        print(json.dumps(
            {
                "records": trace.records,
                "compile_ids": sorted(trace.compile_ids),
                "attempts": trace.attempts,
                "structured_logging_overhead_s": trace.overhead,
                "phases": {
                    name: {"seconds": total.seconds, "count": total.count}
                    for name, total in trace.phases.items()
                },
                "metrics": trace.metrics,
                "triton_kernel_compile_seconds": trace.kernels,
            },
            indent=2,
            default=str,
        ))
        return 0

    for path in paths:
        print(f"   source: {path}")
    emit(trace, args.top_kernels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
