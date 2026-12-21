"""Configuration for the GW2 pipeline.

All paths are stored relative to the repository root so the pipeline is
relocatable.  Configuration is a plain JSON file (no extra dependencies) that
is merged over the defaults below, and the fully resolved configuration is
written into ``outputs/run/resolved_config.json`` for reproducibility.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Seasonal calendar (dataset is wide: Jan/May/Aug/Nov per year, 2000-2024)
# ---------------------------------------------------------------------------
SEASONS: tuple[str, ...] = ("Jan", "May", "Aug", "Nov")
SEASON_TO_INDEX: dict[str, int] = {s: i for i, s in enumerate(SEASONS)}
INDEX_TO_SEASON: dict[int, str] = {i: s for s, i in SEASON_TO_INDEX.items()}
BASE_YEAR = 2000
N_SEASONS_PER_YEAR = 4


def period_index(year: int, season: str) -> int:
    """Absolute seasonal period index (Jan-2000 -> 0)."""
    return (year - BASE_YEAR) * N_SEASONS_PER_YEAR + SEASON_TO_INDEX[season]


def period_to_year_season(period: int) -> tuple[int, str]:
    year = BASE_YEAR + period // N_SEASONS_PER_YEAR
    season = INDEX_TO_SEASON[period % N_SEASONS_PER_YEAR]
    return year, season


# ---------------------------------------------------------------------------
# Configuration tree
# ---------------------------------------------------------------------------
@dataclass
class PathsConfig:
    raw_research_zip: str = "data/raw/research/Quality_controlled_groundwater_levels_over_India.zip"
    # Member inside the zip that holds the *raw* (pre quality-control) research data.
    raw_research_zip_member: str = (
        "Quality_controlled_groundwater_levels_over_India/Input/"
        "1_India_GWLs_2000_2024_wells_within_India.csv"
    )
    raw_research_csv: str = "data/raw/research/extracted/1_India_GWLs_2000_2024_wells_within_India.csv"
    raw_kaggle_csv: str = "data/raw/kaggle/Groundwater India Data.csv"
    output_dir: str = "outputs"


@dataclass
class DatasetMeta:
    name: str = "Quality controlled groundwater levels over India (raw research extract)"
    doi: str = "10.6084/m9.figshare.29293877.v3"
    license: str = "CC BY 4.0"
    publisher: str = "Figshare research dataset (authors' research data release)"
    url: str = "https://doi.org/10.6084/m9.figshare.29293877.v3"
    primary_development_dataset: str = "raw_research_csv"
    measurement_unit: str = "m"
    measurement_convention: str = (
        "Groundwater depth below ground surface in metres; increasing positive "
        "depth indicates groundwater level decline."
    )
    seasonal_cadence: str = "January, May, August, November"
    notes: str = (
        "The primary development dataset is the raw research CSV "
        "(Input/1_India_GWLs_2000_2024_wells_within_India.csv), NOT the "
        "retrospectively quality-controlled subset in Output/."
    )


@dataclass
class IdentityConfig:
    # Coordinates are rounded to this many decimals to form the identity key.
    coord_decimals: int = 4            # ~11 m
    # Wells whose rounded coordinates are within this tolerance (degrees) are
    # treated as *potentially colocated* and share a leakage-prevention group.
    colocation_tol_deg: float = 0.001  # ~110 m
    # Shared station codes always share a leakage group (codes are not unique).
    group_by_shared_code: bool = True


@dataclass
class QCConfig:
    # Statistical rules are fitted on training target periods only.
    train_max_year: int = 2018
    extreme_quantile_low: float = 0.001
    extreme_quantile_high: float = 0.999
    robust_z_threshold: float = 6.0
    min_train_obs_for_well_z: int = 5
    # Documented physical bounds used for *flagging only* (never silent removal).
    documented_max_depth_m: float = 1000.0   # investigation threshold, see QC audit
    documented_min_depth_m: float = -5.0     # investigation threshold, see QC audit


@dataclass
class SplitConfig:
    horizons: tuple[int, ...] = (1, 2, 4)     # next season, two seasons, same season next year
    train_max_year: int = 2018
    val_min_year: int = 2019
    val_max_year: int = 2021
    test_min_year: int = 2022
    test_max_year: int = 2024
    seed: int = 20261220
    # Deterministic leakage-group partition fractions (train/val/test).
    group_train_frac: float = 0.70
    group_val_frac: float = 0.15
    # Geographic block size (degrees) for the spatial-block protocol.
    block_size_deg: float = 2.0
    # Fraction of the final test examples reserved as a blind subset.
    blind_frac: float = 0.25
    protocols: tuple[str, ...] = ("temporal", "spatial", "spatial_block", "spatiotemporal")
    # Expanding-window / rolling-origin validation folds *within* the
    # development period (target periods <= 2021). The 2022-2024 test period
    # is never touched by these folds.
    folds: tuple[dict, ...] = (
        {"name": "fold1", "train_max_year": 2012, "val_min_year": 2013, "val_max_year": 2015},
        {"name": "fold2", "train_max_year": 2015, "val_min_year": 2016, "val_max_year": 2018},
        {"name": "fold3", "train_max_year": 2018, "val_min_year": 2019, "val_max_year": 2021},
    )
    # Temporal embargo (GW2 addendum #2):
    #  T1 — every training label must precede every validation origin
    #       (applies to ALL protocols: validation origins >= train_max_year+1).
    #  T2 — additionally, train+validation labels must precede every test
    #       origin for protocols used for model selection/development
    #       (test origins >= val_max_year+1).
    #  The remaining protocols (spatial, spatial_block) enforce T1 only and
    #       measure pure spatial transfer; this is documented as a limitation
    #       for GW3 model selection.
    strict_test_embargo_protocols: tuple[str, ...] = ("temporal", "spatiotemporal")
    # GW2.5 A4: refuse (default) any change to the frozen example membership.
    # An intentional population revision must be opted into explicitly AND is
    # still recorded as a versioned replacement (previous lock + manifests
    # preserved) before any model training.
    allow_membership_change: bool = False


@dataclass
class SubgroupConfig:
    # Thresholds are fitted on TRAINING data only (or documented criteria).
    large_decline_quantile: float = 0.95   # on annual (horizon-4) signed changes, train labels
    deep_depth_quantile: float = 0.95      # on training-period observation depths
    sparse_history_max_obs: int = 4        # documented: less than one seasonal year of history


@dataclass
class BaselineConfig:
    # Maximum number of seasonal periods to look back for "latest observation
    # of the target season" (4 periods/year -> 100 covers the whole record).
    max_lookback_periods: int = 100
    trend_min_obs: int = 2


@dataclass
class RiskLabelConfig:
    """GW2.5 Part B — experimental groundwater *decline-event* labels.

    These are physical decline-event thresholds defined for this project.
    They are **not** official CGWB resource/extraction classifications and
    must never be reported as such.
    """
    # label name -> threshold in metres of same-season (four-season) annual
    # depth change; positive change = increasing depth = water-level decline
    label_thresholds_m: tuple[tuple[str, float], ...] = (
        ("annual_decline_05m", 0.5),
        ("annual_decline_10m", 1.0),
        ("annual_decline_20m", 2.0),
    )
    primary_label: str = "annual_decline_10m"
    primary_threshold_m: float = 1.0
    # historical decline frequency: minimum aligned same-season annual changes
    # required before the frequency is used (otherwise train prevalence)
    min_annual_changes_for_frequency: int = 1
    # Theil-Sen trend warning: minimum same-season observations at the origin
    min_points_for_trend: int = 2
    # B3 secondary target: three-year same-season deterioration
    sustained_window_seasons: int = 12          # 3 years x 4 seasons
    sustained_cumulative_threshold_m: float = 1.0
    disclaimer: str = (
        "Experimental physical decline-event thresholds for this project; "
        "NOT official CGWB classifications."
    )


@dataclass
class FeatureConfig:
    # Trailing window measured in seasonal periods for the rolling features.
    trailing_window: int = 4


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    dataset: DatasetMeta = field(default_factory=DatasetMeta)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    subgroups: SubgroupConfig = field(default_factory=SubgroupConfig)
    risk: RiskLabelConfig = field(default_factory=RiskLabelConfig)

    # ------------------------------------------------------------------ util
    @property
    def root(self) -> Path:
        return REPO_ROOT

    def resolve(self, rel: str | Path) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.paths.output_dir)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = self.resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @property
    def train_cutoff_period(self) -> int:
        """Last period index that belongs to the training window."""
        return period_index(self.splits.train_max_year, SEASONS[-1])

    @property
    def val_cutoff_period(self) -> int:
        return period_index(self.splits.val_max_year, SEASONS[-1])


def _merge_dataclass(dc: Any, overrides: dict[str, Any]) -> Any:
    """Recursively merge a plain dict of overrides into a dataclass instance."""
    kwargs: dict[str, Any] = {}
    valid = {f.name: f for f in fields(dc)}
    for f in fields(dc):
        current = getattr(dc, f.name)
        if f.name in overrides:
            ov = overrides[f.name]
            if dataclasses.is_dataclass(current) and isinstance(ov, dict):
                kwargs[f.name] = _merge_dataclass(current, ov)
            elif isinstance(current, tuple) and isinstance(ov, (list, tuple)):
                kwargs[f.name] = tuple(ov)
            else:
                kwargs[f.name] = ov
        else:
            kwargs[f.name] = current
    unknown = set(overrides) - set(valid)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return type(dc)(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from JSON (defaults + overrides)."""
    cfg = Config()
    if path is not None:
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        try:
            overrides = json.loads(p.read_text())
        except json.JSONDecodeError as exc:  # clear error messages
            raise ValueError(f"Config file {p} is not valid JSON: {exc}") from exc
        if not isinstance(overrides, dict):
            raise ValueError(f"Config file {p} must contain a JSON object")
        cfg = _merge_dataclass(cfg, overrides)
    return cfg
