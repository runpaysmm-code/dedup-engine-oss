"""Select the work scope independently of the matching algorithm.

Only FULL is implemented. Partial plans must not silently produce a partial
catalog or reuse historical learned state. No identity learning takes place here.
"""
from dataclasses import dataclass
from enum import Enum
from collections.abc import Callable, Sequence
from typing import TypeVar


class ProcessingMode(str, Enum):
    FULL = "full"
    CATEGORY = "category"
    INCREMENTAL = "incremental"


class UnsupportedProcessingMode(NotImplementedError):
    """The requested strategy is recognized but not implemented."""


def require_supported_mode(mode: ProcessingMode | str) -> ProcessingMode:
    selected = ProcessingMode(mode)
    if selected is not ProcessingMode.FULL:
        raise UnsupportedProcessingMode(
            f"{selected.value} is reserved for future validation; use full"
        )
    return selected


@dataclass(frozen=True)
class ProcessingPlan:
    mode: ProcessingMode
    # The current catalog's positional IDs, not persistent product IDs.
    reference_ids: tuple[int, ...]
    matching_ids: tuple[int, ...]


def plan_processing(
    products: Sequence,
    mode: ProcessingMode | str = ProcessingMode.FULL,
) -> ProcessingPlan:
    """Build a fresh plan from current inputs, without reading stored outputs."""
    selected = require_supported_mode(mode)
    ids = tuple(range(len(products)))
    return ProcessingPlan(selected, ids, ids)


T = TypeVar("T")


def execute_processing(
    products: Sequence,
    run_engine: Callable[[Sequence, ProcessingPlan], T],
    *,
    mode: ProcessingMode | str = ProcessingMode.FULL,
) -> T:
    """Invoke one common engine; unsupported modes fail before engine work.

    The engine owns run-local learning and matching. A plan is only a scope
    contract, not learned state. The caller owns input and final output I/O.
    """
    plan = plan_processing(products, mode)
    return run_engine(products, plan)
