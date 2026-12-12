"""The report schema: metric estimates for each system, subset and scenario of an evaluation."""

import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from redgreen_lm.common.records import (
    STRICT_CONFIG,
    ContentId,
    Name,
    NonNegInt,
    Record,
    SystemSpec,
    Track,
    tuple_from_list,
)

_BOOTSTRAP = ("bootstrap", "paired_bootstrap", "clustered_bootstrap")


class Estimate(BaseModel):
    """A metric value with its interval and how the interval was computed.

    The interval need not contain ``value``: a percentile bootstrap interval can exclude the
    point estimate, so no such check is made.

    Attributes:
        value: The point estimate.
        low: Lower interval bound; None exactly for ``"point"``.
        high: Upper interval bound; None exactly for ``"point"``.
        method: How the interval was computed; ``"point"`` means no interval.
        confidence: Confidence level of the interval, in (0, 1); None exactly for ``"point"``.
        n: Number of observations behind the estimate.
        resamples: Bootstrap resamples; set exactly for bootstrap methods.
        seed: Bootstrap seed; set exactly for bootstrap methods.
        clusters: Number of clusters; set exactly for ``"clustered_bootstrap"``.
    """

    model_config = STRICT_CONFIG

    value: float
    low: float | None = None
    high: float | None = None
    method: Literal["point", "wilson", "bootstrap", "paired_bootstrap", "clustered_bootstrap"]
    confidence: Annotated[float, Field(gt=0, lt=1)] | None = None
    n: NonNegInt
    resamples: Annotated[int, Field(gt=0)] | None = None
    seed: int | None = None
    clusters: Annotated[int, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def _check_method(self) -> Self:
        """Require exactly the fields the method uses."""
        interval = {"low": self.low, "high": self.high, "confidence": self.confidence}
        bootstrap = {"resamples": self.resamples, "seed": self.seed}
        if self.method == "point":
            interval |= bootstrap | {"clusters": self.clusters}
            if given := [name for name, value in interval.items() if value is not None]:
                raise ValueError(f'method "point" takes no {", ".join(given)}')
            return self
        if self.low is None or self.high is None or self.confidence is None:
            missing = [name for name, value in interval.items() if value is None]
            raise ValueError(f'method "{self.method}" requires {", ".join(missing)}')
        if self.low > self.high:
            raise ValueError(f"low {self.low} is above high {self.high}")
        is_bootstrap = self.method in _BOOTSTRAP
        if any((value is None) == is_bootstrap for value in bootstrap.values()):
            raise ValueError("resamples and seed must be set exactly for bootstrap methods")
        if (self.clusters is None) == (self.method == "clustered_bootstrap"):
            raise ValueError('clusters must be set exactly for method "clustered_bootstrap"')
        bounds = (self.value, self.low, self.high)
        if self.method == "wilson" and not all(0 <= bound <= 1 for bound in bounds):
            raise ValueError('method "wilson" requires value, low and high in [0, 1]')
        return self


_DRIVE = re.compile(r"^[A-Za-z]:")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class InputFile(BaseModel):
    """A file the report was computed from, by its path relative to the run folder.

    Attributes:
        path: Relative POSIX path with no empty, ``.`` or ``..`` segments and no control
            characters.
        sha256: Content id of the file's bytes, as ``file_sha256`` returns it.
    """

    model_config = STRICT_CONFIG

    path: Name
    sha256: ContentId

    @field_validator("path")
    @classmethod
    def _check_path(cls, path: str) -> str:
        """Reject absolute, Windows-style and non-normalised paths and control characters."""
        if _CONTROL.search(path):
            raise ValueError(f"path {path!r} contains a control character")
        if "\\" in path or _DRIVE.match(path):
            raise ValueError(f"path {path!r} is not a POSIX path")
        if any(segment in ("", ".", "..") for segment in path.split("/")):
            raise ValueError(f"path {path!r} is not a normalised relative path")
        return path


class ReportRow(BaseModel):
    """One estimate of a metric for a system on a subset of the tasks.

    Attributes:
        system_id: ``SystemSpec.system_id`` of the system.
        baseline_system_id: When set, the estimate is the system minus this baseline.
            Required for ``"paired_bootstrap"``; not allowed for ``"point"`` and ``"wilson"``.
        metric: Name of the metric.
        subset: Name of the task subset; ``"all"`` for every task.
        scenario: Name of the evaluation scenario, when there are several.
        estimate: The estimate.
    """

    model_config = STRICT_CONFIG

    system_id: ContentId
    baseline_system_id: ContentId | None = None
    metric: Name
    subset: Name = "all"
    scenario: Name | None = None
    estimate: Estimate

    @model_validator(mode="after")
    def _check_baseline(self) -> Self:
        """Reject a system compared with itself, and a baseline the method cannot use."""
        if self.baseline_system_id == self.system_id:
            raise ValueError("baseline_system_id must differ from system_id")
        method = self.estimate.method
        if method == "paired_bootstrap" and self.baseline_system_id is None:
            raise ValueError('method "paired_bootstrap" requires baseline_system_id')
        if method == "wilson" and self.baseline_system_id is not None:
            raise ValueError(f'method "{method}" takes no baseline_system_id')
        return self


class Report(Record):
    """The results of one evaluation run: the systems compared and their estimates.

    Attributes:
        track: Which track was evaluated.
        split: The dataset split evaluated.
        inputs: The files the report was computed from; paths are unique.
        price_file_id: Content id of the price list used for cost metrics, if any.
        systems: The systems evaluated; their system ids are unique.
        rows: The estimates; each names systems from ``systems`` and has a unique key of
            system, baseline, metric, subset and scenario.
    """

    kind: Literal["report"] = "report"
    track: Track
    split: Literal["validation", "test"]
    inputs: Annotated[tuple[InputFile, ...], BeforeValidator(tuple_from_list)]
    price_file_id: ContentId | None = None
    systems: Annotated[tuple[SystemSpec, ...], BeforeValidator(tuple_from_list)]
    rows: Annotated[tuple[ReportRow, ...], BeforeValidator(tuple_from_list)]

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        """Require unique systems, input paths and row keys, and rows on known systems."""
        system_ids = [system.system_id for system in self.systems]
        if len(set(system_ids)) != len(system_ids):
            raise ValueError("systems must be unique")
        paths = [file.path for file in self.inputs]
        if len(set(paths)) != len(paths):
            raise ValueError("input paths must be unique")
        keys: set[tuple[str | None, ...]] = set()
        for row in self.rows:
            for system_id in (row.system_id, row.baseline_system_id):
                if system_id is not None and system_id not in system_ids:
                    raise ValueError(f"row names unknown system {system_id}")
            key = (row.system_id, row.baseline_system_id, row.metric, row.subset, row.scenario)
            if key in keys:
                raise ValueError(f"duplicate row {key}")
            keys.add(key)
        return self
