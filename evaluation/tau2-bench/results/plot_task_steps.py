#!/usr/bin/env python3
"""Plot total steps per task from output JSON files only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

def parse_result_file(json_path: Path) -> tuple[int, int, float] | None:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        task_id = int(payload["task_id"])
        reward = float(payload["reward"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None

    max_step_idx = -1
    for msg in payload.get("messages", []):
        raw_data = msg.get("raw_data") if isinstance(msg, dict) else None
        step_timing = raw_data.get("step_timing") if isinstance(raw_data, dict) else None
        step_idx = step_timing.get("step_idx") if isinstance(step_timing, dict) else None
        if isinstance(step_idx, int):
            max_step_idx = max(max_step_idx, step_idx)

    if max_step_idx < 0:
        return None

    total_steps = max_step_idx + 1
    return task_id, total_steps, reward


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot total steps and rewards per task from output JSON files.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("outputs/airline_orchestrator_step_size_5"),
        help="Directory containing output JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("task_steps_bar.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    if not args.results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {args.results_dir}")

    data: list[tuple[int, int, float | None]] = []
    for json_path in sorted(args.results_dir.glob("*.json")):
        parsed = parse_result_file(json_path)
        if parsed is None:
            continue
        data.append(parsed)

    if not data:
        raise RuntimeError("No valid task data found in JSON results.")

    data.sort(key=lambda x: x[0])

    task_ids = [row[0] for row in data]
    steps = [row[1] for row in data]
    colors = []
    for _, step_count, reward in data:
        if step_count == 50:
            colors.append("gray")
        elif reward == 1.0:
            colors.append("green")
        else:
            colors.append("red")

    plt.figure(figsize=(max(12, len(task_ids) * 0.4), 6))
    bars = plt.bar([str(t) for t in task_ids], steps, color=colors)
    plt.xlabel("Task ID")
    plt.ylabel("Total Steps")
    plt.title("Total Steps per Task (Gray: 50 steps, Green: reward=1.0, Red: otherwise)")
    plt.xticks(rotation=90)
    print(f"Average steps: {sum(steps) / len(steps):.2f}")

    for bar, step in zip(bars, steps):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(step),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)

    success = sum(1 for _, _, r in data if r == 1.0)
    print(f"Saved plot to: {args.output}")
    print(f"Tasks plotted: {len(data)}")
    print(f"Green bars (reward=1.0): {success}")
    print(f"Red bars (reward!=1.0): {len(data) - success}")


if __name__ == "__main__":
    main()
