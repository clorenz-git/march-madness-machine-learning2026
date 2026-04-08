from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_RANDOM_SEED = 2026
DEFAULT_SCORING_BY_ROUND = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    model_dir: Path
    reports_dir: Path
    notebooks_dir: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> "ProjectPaths":
        base = Path(root or Path(__file__).resolve().parents[2]).resolve()
        return cls(
            root=base,
            raw_dir=base / "data" / "raw",
            interim_dir=base / "data" / "interim",
            processed_dir=base / "data" / "processed",
            model_dir=base / "models",
            reports_dir=base / "reports",
            notebooks_dir=base / "notebooks",
        )

    def ensure_runtime_dirs(self) -> None:
        for path in (
            self.interim_dir,
            self.processed_dir,
            self.model_dir,
            self.reports_dir,
            self.notebooks_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
