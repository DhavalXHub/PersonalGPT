"""Where everything lives and which port we use. Everything about the user sits under personal/."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("PERSONALGPT_ROOT", Path(__file__).resolve().parents[1]))


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    port: int = 8765
    personal_dir: Path | None = None  # tests point this at a temporary folder

    @property
    def personal(self) -> Path:
        return self.personal_dir or self.root / "personal"

    @property
    def db_path(self) -> Path:
        return self.personal / "personalgpt.db"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def demo_files(self) -> Path:
        """Invented files indexed by default so search can be tried at once (section 6D)."""
        return self.root / "evals" / "person" / "files"

    @property
    def web_dist(self) -> Path:
        return self.root / "web" / "dist"

    @property
    def origins(self) -> frozenset[str]:
        return frozenset({f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"})

    @property
    def hosts(self) -> frozenset[str]:
        return frozenset({f"127.0.0.1:{self.port}", f"localhost:{self.port}"})

    @classmethod
    def from_env(cls) -> "Settings":
        data = os.environ.get("PERSONALGPT_DATA")  # the offline check runs on a throwaway data folder
        return cls(
            port=int(os.environ.get("PERSONALGPT_PORT", "8765")), personal_dir=Path(data) if data else None
        )
