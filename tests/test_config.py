"""Tests for con2phys_config.StrictConfig: a misspelled, unknown, missing or wrongly typed config field raises ConfigError instead of silently using a default."""
import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from con2phys_config import ConfigError, StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Demo(StrictConfig):
    bin_s: float = 0.1
    min_rate_hz: float = 0.5
    label: str = "x"


@dataclasses.dataclass(frozen=True)
class NeedsValue(StrictConfig):
    n_boot: int


def test_defaults_and_override():
    assert Demo.from_dict().bin_s == 0.1
    assert Demo.from_dict({"bin_s": 0.05}).bin_s == 0.05
    assert Demo.from_dict({"bin_s": 1}).bin_s == 1  # int accepted for a float field


def test_misspelled_field_raises_and_suggests():
    with pytest.raises(ConfigError) as e:
        Demo.from_dict({"bin_szie": 0.05})
    assert "bin_szie" in str(e.value) and "bin_s" in str(e.value)


def test_unknown_field_raises_even_when_valid_ones_present():
    with pytest.raises(ConfigError):
        Demo.from_dict({"bin_s": 0.1, "totally_new": 1})


def test_missing_required_field_raises():
    with pytest.raises(ConfigError):
        NeedsValue.from_dict({})
    assert NeedsValue.from_dict({"n_boot": 100}).n_boot == 100


def test_wrong_type_raises():
    with pytest.raises(ConfigError):
        Demo.from_dict({"bin_s": "fast"})
    with pytest.raises(ConfigError):
        Demo.from_dict({"bin_s": True})  # bool is not a number here


def test_frozen_and_roundtrip():
    c = Demo.from_dict({"label": "y"})
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.bin_s = 9
    assert Demo.from_dict(c.to_dict()) == c
