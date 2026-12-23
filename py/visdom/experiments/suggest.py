#!/usr/bin/env python3

# Copyright 2017-present, The Visdom Authors
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dependency-free experiment parameter suggestions.

The baseline deliberately has no random state or optimizer dependency.  A
valid space is either a two-number range, a non-empty list of choices, or a
boolean choice list.  With history, the run with the highest mean of its latest
numeric metric values is replayed.  Without a complete run, numeric ranges use
their midpoint, categorical spaces use their first choice, and boolean spaces
use ``False`` when available.
"""

import math
from collections.abc import Mapping
from numbers import Real


class SearchSpaceError(ValueError):
    """Raised when a suggestion search space cannot be interpreted."""


def _numeric(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def _choices(value, name):
    if not isinstance(value, list) or not value:
        raise SearchSpaceError("'{0}' choices must be a non-empty list".format(name))
    return "choices", value


def _parse_spec(name, spec):
    if isinstance(spec, Mapping):
        kind = spec.get("type")
        if kind in ("numeric", "number", "range") or (
            kind is None and ("min" in spec or "max" in spec)
        ):
            low = spec.get("min", spec.get("low"))
            high = spec.get("max", spec.get("high"))
            if not (_numeric(low) and _numeric(high) and low <= high):
                raise SearchSpaceError(
                    "'{0}' numeric space must have finite min/max with min <= max".format(
                        name
                    )
                )
            return "numeric", (low, high)
        if kind in ("boolean", "bool"):
            choices = spec.get("choices", [False, True])
            if (
                not isinstance(choices, list)
                or not choices
                or not all(isinstance(choice, bool) for choice in choices)
            ):
                raise SearchSpaceError(
                    "'{0}' boolean choices must be booleans".format(name)
                )
            return "boolean", choices
        if kind in ("categorical", "category", None):
            return _choices(spec.get("choices", spec.get("values")), name)
        raise SearchSpaceError("'{0}' has an unknown search-space type".format(name))

    if isinstance(spec, bool):
        return "boolean", [False, True]
    if isinstance(spec, list):
        if not spec:
            raise SearchSpaceError(
                "'{0}' choices must be a non-empty list".format(name)
            )
        if len(spec) == 2 and all(_numeric(value) for value in spec):
            low, high = spec
            if low > high:
                raise SearchSpaceError(
                    "'{0}' numeric range must be ordered".format(name)
                )
            return "numeric", (low, high)
        if all(isinstance(choice, bool) for choice in spec):
            return "boolean", spec
        return "choices", spec
    raise SearchSpaceError(
        "'{0}' must be a numeric range, choices list, or boolean".format(name)
    )


def _default(kind, values):
    if kind == "numeric":
        low, high = values
        midpoint = low + (high - low) / 2
        return (
            int(midpoint)
            if isinstance(low, int) and isinstance(high, int)
            else midpoint
        )
    if kind == "boolean" and False in values:
        return False
    return values[0]


def _metric_score(experiment):
    values = experiment.latest_metric_values()
    numeric = [value for value in values.values() if _numeric(value)]
    return sum(numeric) / len(numeric) if numeric else None


def suggest(experiments, params):
    """Return a stable baseline suggestion for ``params`` and ``experiments``."""
    if not isinstance(params, Mapping):
        raise SearchSpaceError("'params' must be an object")
    experiments = list(experiments)
    parsed = {name: _parse_spec(name, spec) for name, spec in params.items()}
    defaults = {name: _default(kind, values) for name, (kind, values) in parsed.items()}

    complete = []
    for experiment in experiments:
        observed = {param.key: param.value for param in experiment.params}
        if not all(name in observed for name in parsed):
            continue
        if not all(
            (
                kind == "numeric"
                and _numeric(observed[name])
                and values[0] <= observed[name] <= values[1]
            )
            or (kind != "numeric" and observed[name] in values)
            for name, (kind, values) in parsed.items()
        ):
            continue
        complete.append((experiment, _metric_score(experiment), observed))

    if not complete:
        return {
            "status": "empty",
            "suggestion": defaults,
            "observations": len(experiments),
            "considered": 0,
            "best_experiment": None,
        }

    def rank(item):
        experiment, score, _ = item
        return (
            score is not None,
            score if score is not None else 0,
            experiment.created_at,
            experiment.env_id,
        )

    best, score, observed = max(complete, key=rank)
    return {
        "status": "ok",
        "suggestion": {name: observed[name] for name in parsed},
        "observations": len(experiments),
        "considered": len(complete),
        "best_experiment": best.env_id,
        "metric_score": score,
    }
