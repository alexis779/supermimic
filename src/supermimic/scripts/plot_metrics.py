"""Render a loss/reward chart from metrics.jsonl for PPO comparison later."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
  rows = []
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line:
      continue
    rows.append(json.loads(line))
  return rows


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("metrics", type=Path, help="Path to metrics.jsonl")
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("loss_chart.png"),
    help="Output PNG path",
  )
  args = parser.parse_args()

  rows = load_rows(args.metrics)
  if not rows:
    raise SystemExit(f"No rows in {args.metrics}")

  import matplotlib.pyplot as plt

  steps = [r.get("step", i) for i, r in enumerate(rows)]
  preferred = ["Loss/state", "Policy/bc_loss", "Policy/value_function", "state", "bc_loss", "value_function"]
  available = set()
  for r in rows:
    available.update(r.keys())
  loss_keys = [k for k in preferred if k in available]
  if not loss_keys:
    loss_keys = sorted(k for k in available if "loss" in k.lower())
  if not loss_keys:
    sample = next((r for r in rows if len(r) > 2), rows[0])
    loss_keys = [
      k
      for k, v in sample.items()
      if k not in {"step"} and isinstance(v, (int, float)) and not str(k).startswith("Perf/")
    ][:3]

  fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
  ax0, ax1 = axes

  for key in loss_keys:
    ys = [r.get(key) for r in rows]
    if any(v is not None for v in ys):
      ax0.plot(steps, ys, label=key)
  ax0.set_ylabel("Loss")
  ax0.set_title("SuperMimic training losses")
  ax0.legend(loc="best")
  ax0.grid(True, alpha=0.3)

  reward_key = "Train/mean_reward"
  if any(reward_key in r for r in rows):
    ax1.plot(steps, [r.get(reward_key) for r in rows], color="tab:green", label=reward_key)
  ax1.set_xlabel("Log step")
  ax1.set_ylabel("Mean reward")
  ax1.set_title("Episode reward (for later PPO overlay)")
  ax1.legend(loc="best")
  ax1.grid(True, alpha=0.3)

  fig.tight_layout()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out, dpi=140)
  print(f"[INFO] Wrote {args.out}")


if __name__ == "__main__":
  main()
