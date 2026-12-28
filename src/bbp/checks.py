"""Invariant checks.

Every stage records its checks through a `CheckLog`. A failed check with
severity "error" stops the run (unless --keep-going); "warn" is reported
and written to data/logs/checks_<stage>.json so it shows up in the release.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("bbp")


class CheckFailed(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    passed: bool
    severity: str  # "error" | "warn"
    detail: str = ""
    value: Any = None


@dataclass
class CheckLog:
    stage: str
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "", value: Any = None, severity: str = "error") -> bool:
        passed = bool(passed)
        self.checks.append(Check(name, passed, severity, detail, _jsonable(value)))
        level = logging.INFO if passed else (logging.ERROR if severity == "error" else logging.WARNING)
        status = "PASS" if passed else ("FAIL" if severity == "error" else "WARN")
        log.log(level, "[%s] %s %s%s", self.stage, status, name, f" — {detail}" if detail else "")
        return passed

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"stage": self.stage, "checks": [asdict(c) for c in self.checks]}, fh, indent=2, ensure_ascii=False)

    def raise_if_failed(self) -> None:
        if self.failures:
            names = ", ".join(c.name for c in self.failures)
            raise CheckFailed(f"{len(self.failures)} check(s) failed in stage '{self.stage}': {names}")


# These stages only draw or format: their checks are never counted, released or loaded.
DRAWING_STAGES = frozenset({"paper", "figures", "explore", "landcover"})  # landcover: the rasters Fig 2 draws
# In the release and in the Monitor's report, but not in the paper: a subtotal of its own.
PLATFORM_STAGES = frozenset({"sanitation"})


def read_check_logs(logs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """stage -> its checks, from `checks_*.json`, without DRAWING_STAGES.

    The manifest, numbers.json, the workflow figure and `bbp load` all read the logs here and count them with
    `check_totals`, so they give the same number.
    """
    out = {}
    for p in sorted(Path(logs_dir).glob("checks_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if data["stage"] not in DRAWING_STAGES:
            out[str(data["stage"])] = data.get("checks") or []
    return out


def summarise(checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Total and passed as numbers; failed (error) and warnings (warn) as the names of the checks."""
    return {"total": len(checks), "passed": sum(bool(c["passed"]) for c in checks),
            "failed": [c["name"] for c in checks if not c["passed"] and c["severity"] == "error"],
            "warnings": [c["name"] for c in checks if not c["passed"] and c["severity"] == "warn"]}


def paper_stages(by_stage: dict[str, Any]) -> list[str]:
    """The stages counted for the paper: all that produce or publish its tables."""
    return [s for s in by_stage if s not in DRAWING_STAGES | PLATFORM_STAGES]


def check_totals(by_stage: dict[str, list]) -> dict[str, int]:
    """Number of checks: `paper`, the `sanitation` subtotal, and `all` (their sum)."""
    paper = sum(len(by_stage[s]) for s in paper_stages(by_stage))
    platform = sum(len(c) for s, c in by_stage.items() if s in PLATFORM_STAGES)
    return {"paper": paper, "sanitation": platform, "all": paper + platform}


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        if hasattr(value, "tolist"):
            return value.tolist()
        return str(value)
