#!/usr/bin/env python3
import argparse
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt


TS_FMT = "%Y-%m-%d %H:%M:%S.%f"

AGENT_RE = re.compile(r"Step\s+\d+:\s+Agent response generated in\s+([0-9]*\.?[0-9]+)s")
USER_RE = re.compile(r"Step\s+\d+:\s+User response generated in\s+([0-9]*\.?[0-9]+)s")
AGENT_STEP_RE = re.compile(r"Step\s+(\d+):\s+Agent response generated in\s+([0-9]*\.?[0-9]+)s")
USER_STEP_RE = re.compile(r"Step\s+(\d+):\s+User response generated in\s+([0-9]*\.?[0-9]+)s")
STEP_RE = re.compile(r"Step\s+(\d+):")
ORCH_START_RE = re.compile(r"Starting orchestrator decision-making")
ORCH_END_RE = re.compile(r"Finished applying orchestrator routing")
ENV_CALL_RE = re.compile(r"Step\s+\d+:\s+Executing\s+\d+\s+tool call\(s\)")
TS_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})")
TASK_HEADER_RE = re.compile(r"Task\s+(\d+)")
STEP_COMPLETED_RE = re.compile(r"Step\s+(\d+)\s+completed")
DB_MATCH_RE = re.compile(r"db_match\s*[:=]\s*(true|false)", re.IGNORECASE)


def parse_timestamp(line: str):
    m = TS_PREFIX_RE.match(line)
    if not m:
        return None
    return datetime.strptime(m.group(1), TS_FMT)

def extract_task_lines(log_path: Path, task_id: int):
    lines = []
    current_task = None
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            mh = TASK_HEADER_RE.search(line)
            if mh:
                current_task = int(mh.group(1))
            if current_task == task_id:
                lines.append(line.rstrip("\n"))
    return lines


def analyze(log_path: Path):
    agent_times = []
    user_times = []
    orch_times = []
    env_call_count = 0

    orch_start_stack = []

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")

            ma = AGENT_RE.search(line)
            if ma:
                agent_times.append(float(ma.group(1)))

            mu = USER_RE.search(line)
            if mu:
                user_times.append(float(mu.group(1)))

            if ORCH_START_RE.search(line):
                ts = parse_timestamp(line)
                if ts is not None:
                    orch_start_stack.append(ts)

            if ORCH_END_RE.search(line):
                ts = parse_timestamp(line)
                if ts is not None and orch_start_stack:
                    start_ts = orch_start_stack.pop(0)
                    orch_times.append((ts - start_ts).total_seconds())
            
            if ENV_CALL_RE.search(line):
                env_call_count += 1

    return {
        "agent_times": agent_times,
        "user_times": user_times,
        "orchestrator_times": orch_times,
        "orchestrator_unmatched_starts": len(orch_start_stack),
        "call_counts": {
            "agent": len(agent_times),
            "user": len(user_times),
            "orchestrator": len(orch_times),
            "env": env_call_count,
        },
    }

def get_step_latency_trajectory(log_path: Path, task_id: int):
    lines = extract_task_lines(log_path, task_id)
    step_data = {}
    orch_start_queue = []
    last_step_seen = None

    for line in lines:
        ms = STEP_RE.search(line)
        if ms:
            last_step_seen = int(ms.group(1))

        ma = AGENT_STEP_RE.search(line)
        if ma:
            step = int(ma.group(1))
            step_data.setdefault(step, {"agent": 0.0, "user": 0.0, "orchestrator": 0.0})
            step_data[step]["agent"] = float(ma.group(2))
            last_step_seen = step

        mu = USER_STEP_RE.search(line)
        if mu:
            step = int(mu.group(1))
            step_data.setdefault(step, {"agent": 0.0, "user": 0.0, "orchestrator": 0.0})
            step_data[step]["user"] = float(mu.group(2))
            last_step_seen = step

        if ORCH_START_RE.search(line):
            ts = parse_timestamp(line)
            if ts is not None and last_step_seen is not None:
                orch_start_queue.append((last_step_seen, ts))

        if ORCH_END_RE.search(line):
            ts = parse_timestamp(line)
            if ts is not None and orch_start_queue:
                step, start_ts = orch_start_queue.pop(0)
                step_data.setdefault(step, {"agent": 0.0, "user": 0.0, "orchestrator": 0.0})
                step_data[step]["orchestrator"] += (ts - start_ts).total_seconds()

    return step_data


def summarize(times):
    if not times:
        return {"count": 0, "total": 0.0, "avg": 0.0}
    total = sum(times)
    return {"count": len(times), "total": total, "avg": total / len(times)}


def plot_bars(agent_total, user_total, orch_total, save_path: Path):
    labels = ["Orchestrator", "Agent", "User"]
    values = [orch_total, agent_total, user_total]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=colors)
    plt.ylabel("Time (seconds)")
    plt.title("Runtime Breakdown for Tau2bench Airline Task")

    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}s", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_call_counts(call_counts: dict, save_path: Path, num_tasks: int):
    labels = ["agent", "user", "orchestrator", "tool_calls"]
    label_names = ["agent", "user", "orchestrator", "env"]
    values = [call_counts.get(k, 0) // 14 for k in label_names]
    colors = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=colors)
    plt.ylabel("Number of calls")
    plt.title("Call Count Breakdown")

    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_step_latency_trajectory(step_data: dict, save_path: Path, task_id: int):
    steps = sorted(step_data.keys())
    if not steps:
        print(f"No step-level latency data found for task_id={task_id}.")
        return

    agent_vals = [step_data[s]["agent"] for s in steps]
    user_vals = [step_data[s]["user"] for s in steps]
    orch_vals = [step_data[s]["orchestrator"] for s in steps]

    x = list(range(len(steps)))
    w = 0.27
    plt.figure(figsize=(max(10, len(steps) * 0.5), 5))
    b1 = plt.bar([i - w for i in x], orch_vals, width=w, label="orchestrator", color="#1f77b4")
    b2 = plt.bar([i for i in x], agent_vals, width=w, label="agent", color="#2ca02c")
    b3 = plt.bar([i + w for i in x], user_vals, width=w, label="user", color="#ff7f0e")

    plt.xticks(x, [str(s) for s in steps], rotation=70)
    plt.xlabel("Step")
    plt.ylabel("Latency (seconds)")
    plt.title(f"Step-by-step latency trajectory (task {task_id})")
    plt.legend()

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                plt.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def parse_task_steps_and_db_match(log_path: Path):
    """
    Parse per-task max step index and db_match outcome from output_result logs.
    Returns list of dicts: {"task_id": int, "steps": int, "db_match": bool|None}.
    """
    task_stats = {}
    current_task = None

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")

            mh = TASK_HEADER_RE.search(line)
            if mh:
                current_task = int(mh.group(1))
                task_stats.setdefault(
                    current_task,
                    {"max_step": -1, "db_match": None},
                )

            if current_task is None:
                continue

            ms = STEP_COMPLETED_RE.search(line)
            if ms:
                step_idx = int(ms.group(1))
                if step_idx > task_stats[current_task]["max_step"]:
                    task_stats[current_task]["max_step"] = step_idx

            md = DB_MATCH_RE.search(line)
            if md:
                task_stats[current_task]["db_match"] = md.group(1).lower() == "true"

    results = []
    for task_id in sorted(task_stats):
        max_step = task_stats[task_id]["max_step"]
        # step index starts at 0, so number of steps is max_step+1 if any step exists
        step_count = max_step + 1 if max_step >= 0 else 0
        results.append(
            {
                "task_id": task_id,
                "steps": step_count,
                "db_match": task_stats[task_id]["db_match"],
            }
        )
    return results

def plot_steps_per_task(task_step_stats: list[dict], save_path: Path):
    if not task_step_stats:
        print("No task-level stats found; skipping steps-per-task plot.")
        return

    task_ids = [d["task_id"] for d in task_step_stats]
    steps = [d["steps"] for d in task_step_stats]
    colors = []
    for d in task_step_stats:
        if d["db_match"] is True:
            colors.append("#2ca02c")  # green: success
        elif d["db_match"] is False:
            colors.append("#d62728")  # red: failure
        else:
            colors.append("#7f7f7f")  # gray: unknown/missing

    plt.figure(figsize=(max(10, len(task_ids) * 0.35), 5))
    bars = plt.bar([str(t) for t in task_ids], steps, color=colors)
    plt.xlabel("Task ID")
    plt.ylabel("Number of steps")
    plt.title("Steps per task (green=db_match true, red=db_match false)")
    plt.xticks(rotation=75)

    for b, v in zip(bars, steps):
        plt.text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyze agent/user/orchestrator time from tau2 output logs.")
    parser.add_argument("input_file", type=Path, help="Path to output_result log file")
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=Path("orchestrator_time_barplot.png"),
        help="Path to save bar plot image (PNG)",
    )
    parser.add_argument(
        "--calls-plot-out",
        type=Path,
        default=Path("orchestrator_call_counts_barplot.png"),
        help="Path to save call-count bar plot image (PNG)",
    )
    parser.add_argument(
        "--step-plot-out",
        type=Path,
        default=Path("orchestrator_step_latency_barplot.png"),
        help="Path to save step-by-step latency bar plot image (PNG)",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=0,
        help="Task id to use for the step-by-step latency trajectory plot.",
    )
    parser.add_argument(
        "--steps-per-task-plot-out",
        type=Path,
        default=Path("steps_per_task_db_match_barplot.png"),
        help="Path to save per-task step-count plot with db_match coloring (PNG).",
    )
    args = parser.parse_args()

    metrics = analyze(args.input_file)

    agent_summary = summarize(metrics["agent_times"])
    user_summary = summarize(metrics["user_times"])
    orch_summary = summarize(metrics["orchestrator_times"])

    plot_bars(orch_summary["avg"], agent_summary["avg"], user_summary["avg"],  args.plot_out)
    num_tasks = len(metrics["agent_times"])
    plot_call_counts(metrics["call_counts"], args.calls_plot_out, num_tasks)
    step_data = get_step_latency_trajectory(args.input_file, args.task_id)
    plot_step_latency_trajectory(step_data, args.step_plot_out, args.task_id)
    task_step_stats = parse_task_steps_and_db_match(args.input_file)
    plot_steps_per_task(task_step_stats, args.steps_per_task_plot_out)

    print("Analysis complete")
    print(f"Input: {args.input_file}")
    print(f"Plot saved to: {args.plot_out}")
    print(f"Calls plot saved to: {args.calls_plot_out}")
    print(f"Step trajectory plot saved to: {args.step_plot_out} (task_id={args.task_id})")
    print(f"Steps-per-task plot saved to: {args.steps_per_task_plot_out}")
    print()
    print("Agent:")
    print(f"  count={agent_summary['count']} total={agent_summary['total']:.3f}s avg={agent_summary['avg']:.3f}s")
    print("User:")
    print(f"  count={user_summary['count']} total={user_summary['total']:.3f}s avg={user_summary['avg']:.3f}s")
    print("Orchestrator:")
    print(f"  count={orch_summary['count']} total={orch_summary['total']:.3f}s avg={orch_summary['avg']:.3f}s")
    print(f"  unmatched_orchestrator_starts={metrics['orchestrator_unmatched_starts']}")
    print("Call counts:")
    print(
        f"  agent={metrics['call_counts']['agent']} "
        f"user={metrics['call_counts']['user']} "
        f"orchestrator={metrics['call_counts']['orchestrator']} "
        f"env={metrics['call_counts']['env']}"
    )


if __name__ == "__main__":
    main()
