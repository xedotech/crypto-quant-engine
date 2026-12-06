"""Security-first configuration and dry-run execution guardrails."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ExecutionMode(StrEnum):
    """Supported execution modes; paper/backtest are enforced by default."""

    PAPER = "paper"
    BACKTEST = "backtest"
    LIVE = "live"


class LiveTradingGuardrailError(PermissionError):
    """Raised when live execution is attempted while paper/dry-run guardrails are active."""


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {value!r}")


def _parse_env_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip().strip('"').strip("'")
    return parsed


@dataclass(slots=True)
class TradingConfig:
    """Runtime configuration with strict paper-mode defaults and secret redaction."""

    mode: ExecutionMode = ExecutionMode.PAPER
    dry_run: bool = True
    allow_live: bool = False
    exchange: str = "paper-sim"
    api_key: str = field(default="", repr=False)
    api_secret: str = field(default="", repr=False)
    taker_fee_bps: float = 10.0
    maker_fee_bps: float = 10.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = ExecutionMode(self.mode.lower())
        if self.taker_fee_bps < 0 or self.maker_fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Fees and slippage must be non-negative.")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        env_file: str | Path | None = None,
    ) -> TradingConfig:
        """Build configuration from environment variables and optional .env file."""
        merged: dict[str, str] = {}
        if env_file is not None:
            env_path = Path(env_file)
            if env_path.exists():
                merged.update(_parse_env_file(env_path))
        source = os.environ if env is None else env
        merged.update(source)

        mode_raw = merged.get("CRYPTOQUANT_MODE", ExecutionMode.PAPER.value)
        return cls(
            mode=ExecutionMode(mode_raw.strip().lower()),
            dry_run=_parse_bool(merged.get("CRYPTOQUANT_DRY_RUN"), True),
            allow_live=_parse_bool(merged.get("CRYPTOQUANT_ALLOW_LIVE"), False),
            exchange=merged.get("CRYPTOQUANT_EXCHANGE", "paper-sim").strip() or "paper-sim",
            api_key=merged.get("CRYPTOQUANT_API_KEY", "").strip(),
            api_secret=merged.get("CRYPTOQUANT_API_SECRET", "").strip(),
            taker_fee_bps=float(merged.get("CRYPTOQUANT_TAKER_FEE_BPS", "10.0")),
            maker_fee_bps=float(merged.get("CRYPTOQUANT_MAKER_FEE_BPS", "10.0")),
            slippage_bps=float(merged.get("CRYPTOQUANT_SLIPPAGE_BPS", "5.0")),
        )

    def assert_paper_safe(self, *, live_requested: bool = False) -> None:
        """Block any accidental live order routing unless explicitly unlocked."""
        if not live_requested and self.mode is not ExecutionMode.LIVE:
            return
        if self.dry_run or not self.allow_live or self.mode is not ExecutionMode.LIVE:
            raise LiveTradingGuardrailError(
                "Live order execution blocked by paper/dry-run guardrail. "
                "Simulation mode is enforced by default."
            )
        if not self.api_key or not self.api_secret:
            raise LiveTradingGuardrailError(
                "Live order execution blocked: CRYPTOQUANT_API_KEY and "
                "CRYPTOQUANT_API_SECRET must both be set."
            )

    def redacted_dict(self) -> dict[str, Any]:
        """Return a log-safe dictionary with API credentials redacted."""
        return {
            "mode": self.mode.value,
            "dry_run": self.dry_run,
            "allow_live": self.allow_live,
            "exchange": self.exchange,
            "api_key": "***REDACTED***" if self.api_key else "",
            "api_secret": "***REDACTED***" if self.api_secret else "",
            "taker_fee_bps": self.taker_fee_bps,
            "maker_fee_bps": self.maker_fee_bps,
            "slippage_bps": self.slippage_bps,
        }
