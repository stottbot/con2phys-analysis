"""Strict analysis configs for every CON2PHYS script.

Why this exists: the van der Meer lab's ProcessConfig2 silently accepts misspelled config
fields, so a typo such as `bin_szie` runs with the default and nothing
warns. Every question script defines its choices as a subclass of StrictConfig instead:

    @dataclass(frozen=True)
    class Q04Config(StrictConfig):
        bin_s: float = 0.1
        min_rate_hz: float = 0.5

    cfg = Q04Config.from_dict({"bin_s": 0.05})       # ok
    cfg = Q04Config.from_dict({"bin_szie": 0.05})    # raises ConfigError, suggests "bin_s"

Unknown keys are an error, never a warning. Configs are frozen (no edits after creation) and
are written into every run's receipt via to_dict().
"""
import dataclasses
import difflib
import json


class ConfigError(ValueError):
    """Raised for an unknown, missing or wrongly typed config field."""


@dataclasses.dataclass(frozen=True)
class StrictConfig:
    @classmethod
    def from_dict(cls, d=None):
        d = dict(d or {})
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = [k for k in d if k not in fields]
        if unknown:
            msgs = []
            for k in unknown:
                near = difflib.get_close_matches(k, list(fields), n=2, cutoff=0.5)
                msgs.append(f"{k!r}" + (f" (did you mean {near}?)" if near else ""))
            raise ConfigError(f"{cls.__name__}: unknown config field(s): {', '.join(msgs)}. "
                              f"Valid fields: {sorted(fields)}")
        missing = [n for n, f in fields.items() if f.default is dataclasses.MISSING
                   and f.default_factory is dataclasses.MISSING and n not in d]
        if missing:
            raise ConfigError(f"{cls.__name__}: missing required field(s): {missing}")
        for k, v in d.items():
            want = fields[k].type
            if isinstance(want, type) and want in (int, float, str, bool):
                ok = isinstance(v, want) or (want is float and isinstance(v, int) and not isinstance(v, bool))
                if want is int and isinstance(v, bool):
                    ok = False
                if not ok:
                    raise ConfigError(f"{cls.__name__}.{k}: expected {want.__name__}, got {type(v).__name__} ({v!r})")
        return cls(**d)

    def to_dict(self):
        return dataclasses.asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)
