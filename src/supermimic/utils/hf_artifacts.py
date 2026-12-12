"""Hugging Face Hub helpers for motions and model checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

_CACHE_DIR = Path.home() / ".cache" / "supermimic" / "hf"


def download_motion_npz(
  dataset_id: str,
  *,
  filename: str = "motion.npz",
  revision: str | None = None,
) -> str:
  """Download ``motion.npz`` from an HF dataset repo. Returns a local path."""
  path = hf_hub_download(
    repo_id=dataset_id,
    repo_type="dataset",
    filename=filename,
    revision=revision,
    cache_dir=str(_CACHE_DIR / "datasets"),
  )
  print(f"[INFO] Loaded HF motion: {dataset_id}/{filename} -> {path}")
  return path


def download_hf_motions(dataset_spec: str | None) -> str | list[str] | None:
  """Download one or more motion files from HF dataset ids.

  ``dataset_spec`` is a comma-separated list of ``repo_id`` or
  ``repo_id:filename`` (default filename ``motion.npz``). Optional
  ``@revision`` suffix: ``repo_id@rev`` or ``repo_id:file@rev``.
  """
  if not dataset_spec:
    return None

  paths: list[str] = []
  for part in dataset_spec.split(","):
    part = part.strip()
    if not part:
      continue
    revision = None
    if "@" in part:
      part, revision = part.rsplit("@", 1)
    if ":" in part:
      repo_id, filename = part.split(":", 1)
    else:
      repo_id, filename = part, "motion.npz"
    paths.append(
      download_motion_npz(repo_id, filename=filename, revision=revision)
    )

  print(f"[INFO] Loaded {len(paths)} HF motion(s)")
  return paths if len(paths) > 1 else paths[0]


def download_model_dir(
  model_id: str, *, revision: str | None = None
) -> Path:
  """Snapshot-download a model repo; returns the local directory."""
  path = snapshot_download(
    repo_id=model_id,
    repo_type="model",
    revision=revision,
    cache_dir=str(_CACHE_DIR / "models"),
  )
  print(f"[INFO] Loaded HF model: {model_id} -> {path}")
  return Path(path)


def load_run_config(model_dir: Path) -> dict[str, Any]:
  """Load ``run_config.json`` saved next to checkpoint weights."""
  cfg_path = model_dir / "run_config.json"
  if not cfg_path.exists():
    raise FileNotFoundError(f"No run_config.json in {model_dir}")
  return json.loads(cfg_path.read_text())


def save_run_config(log_dir: Path, config: dict[str, Any]) -> Path:
  path = log_dir / "run_config.json"
  path.write_text(json.dumps(config, indent=2, default=str))
  return path


def upload_model_dir(
  local_dir: Path,
  repo_id: str,
  *,
  revision: str | None = None,
  private: bool = False,
) -> str:
  """Create (if needed) and upload ``local_dir`` to an HF model repo.

  Returns the Hub URL. Failures are logged and re-raised by the caller when
  fatal; training may catch and warn.
  """
  api = HfApi()
  api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
  api.upload_folder(
    folder_path=str(local_dir),
    repo_id=repo_id,
    repo_type="model",
    revision=revision,
  )
  url = f"https://huggingface.co/{repo_id}"
  print(f"[INFO] Uploaded checkpoint to {url}")
  return url


def stage_checkpoint_dir(
  log_dir: Path,
  files: list[str],
  *,
  run_config: dict[str, Any] | None = None,
) -> Path:
  """Copy checkpoint files (+ optional run_config / metrics) into a staging dir."""
  stage = log_dir / "hf_upload"
  if stage.exists():
    shutil.rmtree(stage)
  stage.mkdir(parents=True)
  for f in files:
    src = Path(f)
    if src.exists():
      shutil.copy2(src, stage / src.name)
  metrics = log_dir / "metrics.jsonl"
  if metrics.exists():
    shutil.copy2(metrics, stage / "metrics.jsonl")
  if run_config is not None:
    (stage / "run_config.json").write_text(
      json.dumps(run_config, indent=2, default=str)
    )
  return stage
