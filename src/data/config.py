from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class PhishingConfig:

    source: str = "openphish"
    tranco_bare_host_top_n: int = 10_000
    max_per_group_per_month: int = 50


@dataclass(frozen=True, slots=True)
class BenignConfig:

    ratio: int = 2
    platform_share: float = 0.15
    nonplatform_weights: dict[str, float] = field(
        default_factory=lambda: {"popular": 45.0, "longtail": 25.0}
    )
    popular_top_n: int = 100_000
    match_homepage_share: bool = True
    max_per_group: int = 20
    month_borrow_window: int = 1
    match_homepage_per_platform: bool = False
    platform_home_shrinkage: float = 20.0


@dataclass(frozen=True, slots=True)
class BenignCCConfig:

    out_dir: Path = Path("data/interim/benign_cc")
    tranco_top_n: int = 1_000_000
    per_group_cap: int = 10
    platform_cap_per_tenant: int = 2
    supply_margin: float = 1.5
    platform_supply_margin: float | None = None
    min_row_groups_per_crawl: int = 16
    max_row_groups_per_crawl: int = 240
    platform_min_row_groups: int = 8
    platform_max_row_groups: int = 16


@dataclass(frozen=True, slots=True)
class CorpusConfig:

    name: str
    seed: int
    window_start: datetime
    window_end: datetime
    feed_observations: Path
    tranco_path: Path
    tranco_list_id: str
    out_dir: Path
    platform_suffixes: tuple[str, ...]
    extra_platform_domains: tuple[str, ...]
    extra_phishing_url_files: tuple[Path, ...] = ()
    phishing: PhishingConfig = field(default_factory=PhishingConfig)
    benign: BenignConfig = field(default_factory=BenignConfig)
    benign_cc: BenignCCConfig = field(default_factory=BenignCCConfig)

    def platform_icann_domains(self) -> list[str]:
        from src.data.domains import domain_info

        out = {domain_info(s).etld1_icann for s in self.platform_suffixes}
        out |= set(self.extra_platform_domains)
        return sorted(out)

    def to_dict(self) -> dict[str, Any]:

        def conv(v: Any) -> Any:
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, datetime):
                return v.isoformat()
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v

        return conv(asdict(self))


def _dt(value: str | date | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    return _dt(datetime.fromisoformat(str(value)))


def load_config(path: Path | str) -> CorpusConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    inputs = raw["inputs"]
    cfg = CorpusConfig(
        name=raw["name"],
        seed=int(raw["seed"]),
        window_start=_dt(raw["window"]["start"]),
        window_end=_dt(raw["window"]["end"]),
        feed_observations=Path(inputs["feed_observations"]),
        tranco_path=Path(inputs["tranco"]),
        tranco_list_id=str(inputs["tranco_list_id"]),
        out_dir=Path(raw["out_dir"]),
        platform_suffixes=tuple(s.lower() for s in raw["platforms"]["psl_private_suffixes"]),
        extra_platform_domains=tuple(s.lower() for s in raw["platforms"].get("extra_icann_domains", [])),
        extra_phishing_url_files=tuple(Path(p) for p in inputs.get("extra_phishing_url_files", [])),
        phishing=PhishingConfig(**raw.get("phishing", {})),
        benign=BenignConfig(**raw.get("benign", {})),
        benign_cc=BenignCCConfig(
            **{k: (Path(v) if k == "out_dir" else v) for k, v in raw.get("benign_cc", {}).items()}
        ),
    )
    if cfg.window_end <= cfg.window_start:
        raise ValueError("window.end must be after window.start")
    if not 0.0 <= cfg.benign.platform_share < 1.0:
        raise ValueError("benign.platform_share must be in [0, 1)")
    if cfg.benign.ratio < 1:
        raise ValueError("benign.ratio must be >= 1")
    if cfg.benign.platform_home_shrinkage < 0:
        raise ValueError("benign.platform_home_shrinkage must be >= 0")
    return cfg
