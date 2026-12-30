#!/usr/bin/env python3
"""Judge Blood conformance output against ``bml.conformance.v1`` / ``bml.conformance.v2`` fixtures.

Actual output file schema (written by the Blood ``bml.conformance`` binary):

    {
      "schema": "bml.conformance.v2",
      "cases": [
        {"id": "array/add_f64_same", "status": "ok", "outputs": {"out": [[...]]}},
        {"id": "array/ieee754_nonfinite_exact_values", "status": "ok",
         "outputs": {"quot_f64": [["NaN", "+Inf", "-Inf", 4.0]]}},
        {"id": "linalg/error_singular_solve", "status": "error",
         "error_category": "Singular", "error": "Singular"}
      ]
    }

``bml.conformance.v2`` is 100% backward-compatible with ``bml.conformance.v1``:
  * Fixtures and actual documents may declare either ``bml.conformance.v1`` or ``bml.conformance.v2``.
  * ``close`` comparators validate exact positions of ``"NaN"``, ``"+Inf"``, and ``"-Inf"``
    (matching ``docs/parity/README.md``, including the sign of infinity and ignoring NaN payload
    bits) while comparing finite positions with ``|actual - expected| <= atol + rtol * |expected|``.
  * ``expected.status == "error"`` validates ``error_category`` (with backward-compatible fallback
    to ``error`` for ``v1`` fixtures/actuals).
  * ``--plant-bug <kind>`` mutates a copy of the loaded actual outputs in memory (e.g. ``numeric``,
    ``nan-mask``, ``inf-sign``, ``error-category``, ``shape``, ``missing-case``) to falsify the
    harness and prove that defects trigger a non-zero exit code.

Exit codes: 0 all selected fixtures pass, 1 any failure/missing case,
2 unreadable/malformed fixtures or actual file, 3 planted bug escaped detection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterator

SCHEMA_V1 = "bml.conformance.v1"
SCHEMA_V2 = "bml.conformance.v2"
SCHEMA = SCHEMA_V2
SUPPORTED_SCHEMAS = (SCHEMA_V1, SCHEMA_V2)
REPORT_SCHEMA = "bml.judge-report.v2"
NONFINITE_TOKENS = ("NaN", "+Inf", "-Inf")
PLANT_BUG_KINDS = ("numeric", "nan-mask", "inf-sign", "error-category", "shape", "missing-case")
COMPARATOR_KINDS = ("exact", "close", "int_exact")
DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

DTYPE_ALIASES = {
    "f64": "f64",
    "float64": "f64",
    "np.float64": "f64",
    "f32": "f32",
    "float32": "f32",
    "np.float32": "f32",
    "i64": "i64",
    "int64": "i64",
    "np.int64": "i64",
    "bool": "bool",
    "b": "bool",
    "str": "str",
    "string": "str",
}


class FixtureError(Exception):
    """Raised when the fixture directory or a fixture is malformed."""


class ActualFormatError(Exception):
    """Raised when the actual output document is malformed."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _extract_expected_error_category(expected: dict[str, Any]) -> str | list[str] | None:
    has_cat = "error_category" in expected
    has_err = "error" in expected
    if has_cat and has_err and expected["error_category"] != expected["error"]:
        return None
    cat = expected.get("error_category") if has_cat else expected.get("error")
    if isinstance(cat, str) and cat:
        return cat
    if isinstance(cat, list) and cat and all(isinstance(x, str) and x for x in cat):
        return cat
    return None


def load_fixtures(fixtures_dir: Path) -> dict[str, dict[str, Any]]:
    base = Path(fixtures_dir)
    if not base.is_dir():
        raise FixtureError(f"fixtures directory not found: {base}")
    files = sorted(base.rglob("*.json"))
    if not files:
        raise FixtureError(f"no fixture JSON files under {base}")
    fixtures: dict[str, dict[str, Any]] = {}
    for path in files:
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FixtureError(f"cannot parse fixture {path}: {exc}") from exc
        if not isinstance(fixture, dict):
            raise FixtureError(f"fixture {path} is not a JSON object")
        if fixture.get("schema") not in SUPPORTED_SCHEMAS:
            raise FixtureError(
                f"fixture {path} has schema {fixture.get('schema')!r}, expected one of {SUPPORTED_SCHEMAS!r}"
            )
        fid = fixture.get("id")
        if not isinstance(fid, str) or not fid:
            raise FixtureError(f"fixture {path} has no string id")
        if fid in fixtures:
            raise FixtureError(f"duplicate fixture id {fid!r} in {path}")
        expected = fixture.get("expected")
        if not isinstance(expected, dict) or expected.get("status") not in ("ok", "error"):
            raise FixtureError(f"fixture {path} has invalid expected block")
        if expected.get("status") == "error" and _extract_expected_error_category(expected) is None:
            raise FixtureError(f"fixture {path} has status 'error' without valid error_category/error")
        fixtures[fid] = fixture
    return dict(sorted(fixtures.items()))


def load_actual(actual_path: Path) -> dict[str, dict[str, Any]]:
    path = Path(actual_path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActualFormatError(f"cannot parse actual output {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ActualFormatError("actual output root must be a JSON object")
    if doc.get("schema") not in SUPPORTED_SCHEMAS:
        raise ActualFormatError(
            f"actual output schema is {doc.get('schema')!r}, expected one of {SUPPORTED_SCHEMAS!r}"
        )
    cases = doc.get("cases")
    if not isinstance(cases, list):
        raise ActualFormatError("actual output 'cases' must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ActualFormatError(f"actual cases[{i}] is not an object")
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            raise ActualFormatError(f"actual cases[{i}] has no string id")
        if cid in by_id:
            raise ActualFormatError(f"actual output contains duplicate case id {cid!r}")
        status = case.get("status")
        if status not in ("ok", "error"):
            raise ActualFormatError(f"actual case {cid!r} has invalid status {status!r}")
        if status == "error":
            cat = case.get("error_category")
            err = case.get("error")
            if not (isinstance(cat, str) and cat) and not (isinstance(err, str) and err):
                raise ActualFormatError(
                    f"actual case {cid!r} has status 'error' without string 'error_category' or 'error'"
                )
        by_id[cid] = case
    return by_id


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value)


def _classify_nonfinite(value: Any) -> str | None:
    if isinstance(value, str) and value in NONFINITE_TOKENS:
        return value
    if _is_number(value) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "+Inf" if value > 0 else "-Inf"
    return None


def _is_int_strict(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_int_like(value: Any) -> bool:
    if _is_int_strict(value):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _normalize_dtype(dtype: Any) -> Any:
    if not isinstance(dtype, str):
        return dtype
    key = dtype.strip().lower()
    return DTYPE_ALIASES.get(key, key)


def _is_descriptor(value: Any) -> bool:
    return isinstance(value, dict) and "data" in value and ("dtype" in value or "shape" in value)


def _infer_shape(value: Any) -> tuple[int, ...]:
    """Shape of a nested list (scalars have shape ()). Raises on ragged lists."""
    if isinstance(value, list):
        if not value:
            return (0,)
        first = _infer_shape(value[0])
        for item in value[1:]:
            if _infer_shape(item) != first:
                raise ValueError("ragged nested list")
        return (len(value),) + first
    return ()


def _flatten(value: Any) -> Iterator[tuple[tuple[int, ...], Any]]:
    """Yield (index tuple, scalar) in row-major order for nested lists/scalars."""
    def walk(node: Any, prefix: tuple[int, ...]) -> Iterator[tuple[tuple[int, ...], Any]]:
        if isinstance(node, list):
            for i, item in enumerate(node):
                yield from walk(item, prefix + (i,))
        else:
            yield prefix, node

    if isinstance(value, list):
        yield from walk(value, ())
    else:
        yield (), value


def _reshape_flat(flat: list[Any], shape: tuple[int, ...]) -> Any:
    if len(shape) == 1:
        return list(flat)
    stride = math.prod(shape[1:])
    return [
        _reshape_flat(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def _preview(value: Any, limit: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _tolerance(comparator: dict[str, Any], fixture: dict[str, Any]) -> tuple[float, float]:
    base = fixture.get("tolerance") or {}
    rtol = comparator.get("rtol", base.get("rtol", 0.0))
    atol = comparator.get("atol", base.get("atol", 0.0))
    return float(rtol), float(atol)


# ---------------------------------------------------------------------------
# Comparators
# ---------------------------------------------------------------------------

def _validate_array_envelope(
    expected: dict[str, Any],
    actual: Any,
    label: str,
    expect_dtype: str | None,
) -> tuple[Any, list[str], list[str]]:
    """Unwrap actual array and validate dtype/shape against the fixture descriptor.

    Returns (actual_data, messages, warnings). A non-empty messages list means
    the shape/dtype envelope already failed.
    """
    messages: list[str] = []
    warnings: list[str] = []
    e_shape = tuple(int(n) for n in expected.get("shape", []))
    e_dtype = expected.get("dtype")
    a_data = actual

    if isinstance(actual, dict) and "data" in actual:
        a_dtype = actual.get("dtype")
        if a_dtype is not None and _normalize_dtype(a_dtype) != _normalize_dtype(e_dtype):
            messages.append(f"{label}: dtype mismatch: expected {e_dtype!r}, got {a_dtype!r}")
        a_shape = actual.get("shape")
        if a_shape is not None:
            try:
                a_shape_t = tuple(int(n) for n in a_shape)
            except (TypeError, ValueError):
                messages.append(f"{label}: actual shape metadata is not a list of ints: {a_shape!r}")
                a_shape_t = None
            if a_shape_t is not None and a_shape_t != e_shape:
                messages.append(f"{label}: shape metadata mismatch: expected {list(e_shape)}, got {list(a_shape_t)}")
        a_data = actual["data"]

    if expect_dtype is not None and isinstance(actual, dict) and "dtype" in actual:
        if _normalize_dtype(actual.get("dtype")) != _normalize_dtype(expect_dtype):
            messages.append(
                f"{label}: dtype mismatch: expected {expect_dtype!r}, got {actual.get('dtype')!r}"
            )

    if not isinstance(a_data, list):
        messages.append(f"{label}: expected an array (JSON list or {{dtype,shape,data}} object), got {_preview(a_data)}")
        return a_data, messages, warnings

    try:
        inferred = _infer_shape(a_data)
    except ValueError:
        messages.append(f"{label}: actual array is a ragged nested list")
        return a_data, messages, warnings

    if inferred != e_shape:
        if len(inferred) == 1 and len(e_shape) > 1 and inferred[0] == math.prod(e_shape):
            a_data = _reshape_flat(a_data, e_shape)
            warnings.append(
                f"{label}: actual array was a flat list of {inferred[0]} values; "
                f"accepted by reshaping to expected shape {list(e_shape)}"
            )
        else:
            messages.append(f"{label}: shape mismatch: expected {list(e_shape)}, got {list(inferred)}")
    return a_data, messages, warnings


def _compare_close(
    expected_value: Any,
    actual_value: Any,
    rtol: float,
    atol: float,
    label: str,
) -> tuple[list[str], list[str], dict[str, Any]]:
    messages: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {}

    def check_one(ev: Any, av: Any, index: tuple[int, ...] | None) -> tuple[bool, str | None]:
        loc = f" at index {list(index)}" if index else ""
        ev_nf = _classify_nonfinite(ev)
        av_nf = _classify_nonfinite(av)
        if ev_nf is not None:
            info["nonfinite_expected"] = info.get("nonfinite_expected", 0) + 1
            if av_nf != ev_nf:
                return (
                    False,
                    f"{label}{loc}: non-finite mask mismatch: expected {ev_nf!r}, got {_preview(av)}",
                )
            return True, None
        if not _is_finite_number(ev):
            return False, f"{label}: fixture expected value is not a finite number{loc}: {_preview(ev)}"
        if av_nf is not None:
            return False, f"{label}: actual value is non-finite{loc}: {av_nf!r} (expected {ev!r})"
        if not _is_number(av):
            return False, f"{label}: expected number{loc}, got {_preview(av)}"
        if not math.isfinite(av):
            return False, f"{label}: actual value is non-finite{loc}: {av!r} (expected {ev!r})"
        diff = abs(av - ev)
        tol = atol + rtol * abs(ev)
        info["max_abs_diff"] = max(info.get("max_abs_diff", 0.0), diff)
        if diff > tol:
            return False, f"{label}{loc}: expected {ev!r}, got {av!r} (|diff|={diff:.3e} > tol={tol:.3e})"
        return True, None

    if _is_descriptor(expected_value):
        a_data, env_msgs, env_warns = _validate_array_envelope(expected_value, actual_value, label, None)
        messages.extend(env_msgs)
        warnings.extend(env_warns)
        if messages:
            return messages, warnings, info
        e_data = expected_value["data"]
        total = 0
        bad: list[str] = []
        bad_count = 0
        for (idx, ev), (_, av) in zip(_flatten(e_data), _flatten(a_data)):
            total += 1
            ok, msg = check_one(ev, av, idx)
            if not ok:
                bad_count += 1
                if msg and len(bad) < 5:
                    bad.append(msg)
        info["elements"] = total
        info["mismatched_elements"] = bad_count
        if bad_count:
            detail = "; ".join(bad)
            more = f" (+{bad_count - len(bad)} more)" if bad_count > len(bad) else ""
            messages.append(f"{label}: {bad_count}/{total} elements outside tolerance: {detail}{more}")
        return messages, warnings, info

    if isinstance(expected_value, list):
        expected_desc = {
            "dtype": None,
            "shape": list(_infer_shape(expected_value)),
            "data": expected_value,
        }
        return _compare_close(expected_desc, actual_value, rtol, atol, label)

    # scalar expected
    ok, msg = check_one(expected_value, actual_value, None)
    if not ok and msg:
        messages.append(msg)
    return messages, warnings, info


def _compare_exact(expected_value: Any, actual_value: Any, label: str) -> tuple[list[str], list[str]]:
    messages: list[str] = []
    warnings: list[str] = []

    def scalar_exact(ev: Any, av: Any, loc: str) -> str | None:
        if isinstance(ev, bool):
            if not isinstance(av, bool) or av != ev:
                return f"{label}{loc}: expected bool {ev!r}, got {_preview(av)}"
            return None
        if _is_int_strict(ev):
            if not _is_int_strict(av) or av != ev:
                return f"{label}{loc}: expected int {ev!r}, got {_preview(av)}"
            return None
        if isinstance(ev, float):
            if not _is_number(av) or av != ev:
                return f"{label}{loc}: expected {ev!r}, got {_preview(av)}"
            return None
        if isinstance(ev, str):
            if not isinstance(av, str) or av != ev:
                return f"{label}{loc}: expected {ev!r}, got {_preview(av)}"
            return None
        if ev is None:
            if av is not None:
                return f"{label}{loc}: expected null, got {_preview(av)}"
            return None
        if av != ev:
            return f"{label}{loc}: expected {ev!r}, got {_preview(av)}"
        return None

    if _is_descriptor(expected_value) or isinstance(expected_value, list):
        if isinstance(expected_value, list):
            expected_desc = {"dtype": None, "shape": list(_infer_shape(expected_value)), "data": expected_value}
        else:
            expected_desc = expected_value
        a_data, env_msgs, env_warns = _validate_array_envelope(expected_desc, actual_value, label, None)
        messages.extend(env_msgs)
        warnings.extend(env_warns)
        if messages:
            return messages, warnings
        bad: list[str] = []
        bad_count = 0
        for (idx, ev), (_, av) in zip(_flatten(expected_desc["data"]), _flatten(a_data)):
            msg = scalar_exact(ev, av, f" at index {list(idx)}")
            if msg:
                bad_count += 1
                if len(bad) < 5:
                    bad.append(msg)
        if bad_count:
            more = f" (+{bad_count - len(bad)} more)" if bad_count > len(bad) else ""
            messages.append(f"{label}: {bad_count} element(s) not exactly equal: {'; '.join(bad)}{more}")
        return messages, warnings

    msg = scalar_exact(expected_value, actual_value, "")
    if msg:
        messages.append(msg)
    return messages, warnings


def _compare_int_exact(expected_value: Any, actual_value: Any, label: str) -> tuple[list[str], list[str]]:
    messages: list[str] = []
    warnings: list[str] = []

    def scalar_int(ev: Any, av: Any, loc: str) -> str | None:
        if not _is_int_strict(ev):
            return f"{label}{loc}: fixture expected value is not an integer: {_preview(ev)}"
        if not _is_int_like(av):
            return f"{label}{loc}: expected integer {ev!r}, got {_preview(av)}"
        if av != ev:
            return f"{label}{loc}: expected {ev!r}, got {av!r}"
        return None

    if _is_descriptor(expected_value) or isinstance(expected_value, list):
        if isinstance(expected_value, list):
            expected_desc = {"dtype": "i64", "shape": list(_infer_shape(expected_value)), "data": expected_value}
        else:
            expected_desc = expected_value
        e_dtype = expected_desc.get("dtype")
        expect_dtype = e_dtype if _normalize_dtype(e_dtype) == "i64" else None
        a_data, env_msgs, env_warns = _validate_array_envelope(expected_desc, actual_value, label, expect_dtype)
        messages.extend(env_msgs)
        warnings.extend(env_warns)
        if messages:
            return messages, warnings
        bad: list[str] = []
        bad_count = 0
        for (idx, ev), (_, av) in zip(_flatten(expected_desc["data"]), _flatten(a_data)):
            msg = scalar_int(ev, av, f" at index {list(idx)}")
            if msg:
                bad_count += 1
                if len(bad) < 5:
                    bad.append(msg)
        if bad_count:
            more = f" (+{bad_count - len(bad)} more)" if bad_count > len(bad) else ""
            messages.append(f"{label}: {bad_count} element(s) not exactly equal: {'; '.join(bad)}{more}")
        return messages, warnings

    msg = scalar_int(expected_value, actual_value, "")
    if msg:
        messages.append(msg)
    return messages, warnings


# ---------------------------------------------------------------------------
# Case / suite evaluation
# ---------------------------------------------------------------------------

def evaluate_case(fixture: dict[str, Any], actual_case: dict[str, Any] | None) -> dict[str, Any]:
    fid = fixture["id"]
    result: dict[str, Any] = {
        "id": fid,
        "passed": False,
        "missing": False,
        "messages": [],
        "warnings": [],
    }
    if actual_case is None:
        result["missing"] = True
        result["messages"].append("missing from actual output file")
        return result

    expected = fixture["expected"]
    actual_status = actual_case.get("status")
    messages: list[str] = result["messages"]
    warnings: list[str] = result["warnings"]

    if expected.get("status") == "error":
        exp_err = _extract_expected_error_category(expected)
        if exp_err is None:
            messages.append("fixture error: invalid expected error_category/error")
            return result
        if actual_status != "error":
            messages.append(f"expected status 'error' (error_category={exp_err!r}), got status {actual_status!r}")
            return result
        has_cat = "error_category" in actual_case and actual_case.get("error_category") is not None
        has_err = "error" in actual_case and actual_case.get("error") is not None
        if has_cat and has_err and actual_case["error_category"] != actual_case["error"]:
            messages.append(
                f"actual error_category {actual_case['error_category']!r} != error {actual_case['error']!r}"
            )
            return result
        got_err = actual_case.get("error_category") if has_cat else actual_case.get("error")
        if exp_err == "*":
            if not isinstance(got_err, str) or not got_err:
                messages.append(f"expected a non-empty error_category, got {_preview(got_err)}")
        elif isinstance(exp_err, list):
            if got_err not in exp_err:
                messages.append(f"expected error_category in {exp_err!r}, got {got_err!r}")
        elif got_err != exp_err:
            messages.append(f"expected error_category {exp_err!r}, got {got_err!r}")
        result["passed"] = not messages
        return result

    # expected status == "ok"
    if actual_status == "error":
        got_err = actual_case.get("error_category", actual_case.get("error"))
        messages.append(f"actual returned error status: {got_err!r}")
        return result
    if actual_status != "ok":
        messages.append(f"actual status is {actual_status!r}, expected 'ok'")
        return result
    outputs = actual_case.get("outputs")
    if not isinstance(outputs, dict):
        messages.append("actual case has status 'ok' but 'outputs' is missing or not an object")
        return result

    expected_outputs = expected.get("outputs")
    if not isinstance(expected_outputs, dict):
        messages.append("fixture error: expected.outputs is not an object")
        return result
    comparators = fixture.get("comparators") or {}

    for name, exp_value in expected_outputs.items():
        if name not in outputs:
            messages.append(f"missing output '{name}'")
            continue
        comparator = comparators.get(name)
        if not isinstance(comparator, dict):
            messages.append(f"fixture error: no comparator for output '{name}'")
            continue
        kind = comparator.get("kind")
        actual_value = outputs[name]
        if kind == "close":
            try:
                rtol, atol = _tolerance(comparator, fixture)
            except (TypeError, ValueError):
                messages.append(f"fixture error: invalid tolerance for output '{name}'")
                continue
            msgs, warns, _info = _compare_close(exp_value, actual_value, rtol, atol, name)
        elif kind == "exact":
            msgs, warns = _compare_exact(exp_value, actual_value, name)
        elif kind == "int_exact":
            msgs, warns = _compare_int_exact(exp_value, actual_value, name)
        else:
            msgs = [f"fixture error: unknown comparator kind {kind!r} for output '{name}'"]
            warns = []
        messages.extend(msgs)
        warnings.extend(warns)

    extra = [k for k in outputs if k not in expected_outputs]
    if extra:
        warnings.append(f"extra actual outputs ignored: {extra}")

    result["passed"] = not messages
    return result


def evaluate(
    fixtures: dict[str, dict[str, Any]],
    actual_by_id: dict[str, dict[str, Any]],
    selected_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids = sorted(fixtures) if selected_ids is None else list(selected_ids)
    results = [evaluate_case(fixtures[fid], actual_by_id.get(fid)) for fid in ids]
    unknown = sorted(cid for cid in actual_by_id if cid not in fixtures)
    selected_set = set(ids)
    unselected_present = sorted(cid for cid in actual_by_id if cid in fixtures and cid not in selected_set)
    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "missing": sum(1 for r in results if r["missing"]),
        "unknown_actual_cases": unknown,
        "unselected_fixture_cases_present": unselected_present,
    }
    return results, summary


# ---------------------------------------------------------------------------
# Mutant --plant-bug falsification helpers
# ---------------------------------------------------------------------------

def _set_nested_at(node: Any, index: tuple[int, ...], new_value: Any) -> Any:
    if not index:
        return new_value
    cur = node
    for i in index[:-1]:
        cur = cur[i]
    cur[index[-1]] = new_value
    return node


def plant_bug(
    fixtures: dict[str, dict[str, Any]],
    actual_by_id: dict[str, dict[str, Any]],
    selected_ids: list[str],
    kind: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Return a mutated copy of ``actual_by_id`` with a deterministic planted bug."""
    if kind not in PLANT_BUG_KINDS:
        raise ValueError(f"unknown --plant-bug kind {kind!r}; expected one of {PLANT_BUG_KINDS}")
    mutated = copy.deepcopy(actual_by_id)

    if kind == "missing-case":
        for fid in selected_ids:
            if fid in mutated:
                del mutated[fid]
                return mutated, f"dropped case {fid!r} from actual outputs"
        raise FixtureError("--plant-bug missing-case found no present selected case to drop")

    if kind == "error-category":
        for fid in selected_ids:
            fx = fixtures[fid]
            if fx["expected"].get("status") == "error" and fid in mutated:
                case = mutated[fid]
                cur = case.get("error_category", case.get("error", ""))
                replacement = "ShapeMismatch" if cur != "ShapeMismatch" else "Singular"
                case["status"] = "error"
                case["error_category"] = replacement
                case["error"] = replacement
                return mutated, f"flipped {fid!r} error_category from {cur!r} to {replacement!r}"
        # Fallback if selected slice has no error fixture: flip an ok case to error.
        for fid in selected_ids:
            if fid in mutated:
                mutated[fid] = {"id": fid, "status": "error", "error_category": "Singular", "error": "Singular"}
                return mutated, f"flipped ok case {fid!r} to status='error' (Singular)"
        raise FixtureError("--plant-bug error-category found no target case")

    if kind in ("nan-mask", "inf-sign"):
        target_tokens = ("NaN",) if kind == "nan-mask" else ("+Inf", "-Inf")
        for fid in selected_ids:
            fx = fixtures[fid]
            if fx["expected"].get("status") != "ok" or fid not in mutated:
                continue
            outputs = mutated[fid].get("outputs")
            if not isinstance(outputs, dict):
                continue
            for out_name, exp_val in fx["expected"]["outputs"].items():
                comp = (fx.get("comparators") or {}).get(out_name, {})
                if comp.get("kind") != "close" or out_name not in outputs:
                    continue
                act_val = outputs[out_name]
                act_data = act_val["data"] if _is_descriptor(act_val) else act_val
                for idx, item in _flatten(act_data):
                    nf = _classify_nonfinite(item)
                    if nf in target_tokens:
                        bad = 0.0 if kind == "nan-mask" else ("-Inf" if nf == "+Inf" else "+Inf")
                        patched = _set_nested_at(act_data, idx, bad)
                        if _is_descriptor(act_val):
                            act_val["data"] = patched
                        else:
                            outputs[out_name] = patched
                        return mutated, f"mutated {fid!r} output {out_name!r} at {list(idx)}: {nf!r} -> {bad!r}"
        # Fallback when selected subset contains only finite outputs: inject NaN or -Inf into a finite slot.
        injected = "NaN" if kind == "nan-mask" else "-Inf"
        for fid in selected_ids:
            fx = fixtures[fid]
            if fx["expected"].get("status") != "ok" or fid not in mutated:
                continue
            outputs = mutated[fid].get("outputs")
            if not isinstance(outputs, dict):
                continue
            for out_name in fx["expected"]["outputs"]:
                comp = (fx.get("comparators") or {}).get(out_name, {})
                if comp.get("kind") != "close" or out_name not in outputs:
                    continue
                act_val = outputs[out_name]
                act_data = act_val["data"] if _is_descriptor(act_val) else act_val
                for idx, item in _flatten(act_data):
                    if _is_finite_number(item):
                        patched = _set_nested_at(act_data, idx, injected)
                        if _is_descriptor(act_val):
                            act_val["data"] = patched
                        else:
                            outputs[out_name] = patched
                        return mutated, f"injected {injected!r} into finite {fid!r} output {out_name!r} at {list(idx)}"
        raise FixtureError(f"--plant-bug {kind} found no close float output to mutate")

    if kind == "numeric":
        for fid in selected_ids:
            fx = fixtures[fid]
            if fx["expected"].get("status") != "ok" or fid not in mutated:
                continue
            outputs = mutated[fid].get("outputs")
            if not isinstance(outputs, dict):
                continue
            for out_name in fx["expected"]["outputs"]:
                comp = (fx.get("comparators") or {}).get(out_name, {})
                if comp.get("kind") != "close" or out_name not in outputs:
                    continue
                act_val = outputs[out_name]
                act_data = act_val["data"] if _is_descriptor(act_val) else act_val
                for idx, item in _flatten(act_data):
                    if _is_finite_number(item):
                        delta = max(1.0, abs(float(item)) * 0.5 + 1.0)
                        bad = float(item) + delta
                        patched = _set_nested_at(act_data, idx, bad)
                        if _is_descriptor(act_val):
                            act_val["data"] = patched
                        else:
                            outputs[out_name] = patched
                        return mutated, f"perturbed {fid!r} output {out_name!r} at {list(idx)} by +{delta}"
        raise FixtureError("--plant-bug numeric found no finite close output to perturb")

    if kind == "shape":
        for fid in selected_ids:
            fx = fixtures[fid]
            if fx["expected"].get("status") != "ok" or fid not in mutated:
                continue
            outputs = mutated[fid].get("outputs")
            if not isinstance(outputs, dict):
                continue
            for out_name in fx["expected"]["outputs"]:
                if out_name not in outputs:
                    continue
                act_val = outputs[out_name]
                act_data = act_val["data"] if _is_descriptor(act_val) else act_val
                if isinstance(act_data, list) and len(act_data) >= 1:
                    act_data.append(copy.deepcopy(act_data[0]))
                    if _is_descriptor(act_val) and isinstance(act_val.get("shape"), list) and act_val["shape"]:
                        act_val["shape"][0] = int(act_val["shape"][0]) + 1
                    return mutated, f"appended extra slice to {fid!r} output {out_name!r}"
        raise FixtureError("--plant-bug shape found no array output to resize")

    raise AssertionError(f"unhandled plant-bug kind {kind!r}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _select_ids(
    fixtures: dict[str, dict[str, Any]],
    modules: list[str] | None,
    cases: list[str] | None,
) -> list[str]:
    ids = sorted(fixtures)
    if modules:
        known_modules = {f.get("module") for f in fixtures.values()}
        unknown_modules = sorted(set(modules) - known_modules)
        if unknown_modules:
            raise FixtureError(f"unknown --module value(s) {unknown_modules}; known: {sorted(known_modules)}")
        mod_set = set(modules)
        ids = [fid for fid in ids if fixtures[fid].get("module") in mod_set]
    if cases:
        wanted: set[str] = set()
        for spec in cases:
            if spec.endswith("*"):
                prefix = spec[:-1]
                matches = [fid for fid in fixtures if fid.startswith(prefix) or fid.split("/", 1)[-1].startswith(prefix)]
                if not matches:
                    raise FixtureError(f"--case pattern {spec!r} matched no fixture")
                wanted.update(matches)
            else:
                matches = [fid for fid in fixtures if fid == spec or fid.split("/", 1)[-1] == spec]
                if not matches:
                    raise FixtureError(f"--case {spec!r} matched no fixture (use module/case)")
                wanted.update(matches)
        ids = [fid for fid in ids if fid in wanted]
    if not ids:
        raise FixtureError("no fixtures selected by --module/--case filters")
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Judge Blood bml.conformance.v1/v2 actual output against reference fixtures.",
    )
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_DIR, help="fixtures directory")
    parser.add_argument("--actual", type=Path, help="actual output JSON file written by Blood")
    parser.add_argument("--module", action="append", help="only judge fixtures in this module (repeatable)")
    parser.add_argument(
        "--case",
        action="append",
        help="only judge this case id ('module/case' or 'case'); trailing '*' is a prefix match (repeatable)",
    )
    parser.add_argument(
        "--plant-bug",
        choices=PLANT_BUG_KINDS,
        help="plant a deterministic mutant into the loaded actual outputs (must cause FAIL / exit 1)",
    )
    parser.add_argument("--quiet", action="store_true", help="print failures and summary only")
    parser.add_argument("--list", action="store_true", help="list selected fixture ids and exit")
    parser.add_argument("--json-report", type=Path, help="write a machine-readable judge report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        fixtures = load_fixtures(args.fixtures)
        selected_ids = _select_ids(fixtures, args.module, args.case)
    except FixtureError as exc:
        print(f"judge: fixture error: {exc}", file=sys.stderr)
        return 2

    if args.list:
        for fid in selected_ids:
            print(fid)
        print(f"{len(selected_ids)} fixtures", file=sys.stderr)
        return 0

    if args.actual is None:
        parser.error("--actual is required unless --list is used")

    try:
        actual_by_id = load_actual(args.actual)
    except ActualFormatError as exc:
        print(f"judge: actual output error: {exc}", file=sys.stderr)
        return 2

    plant_detail: str | None = None
    if args.plant_bug is not None:
        try:
            actual_by_id, plant_detail = plant_bug(fixtures, actual_by_id, selected_ids, args.plant_bug)
        except FixtureError as exc:
            print(f"judge: plant-bug error: {exc}", file=sys.stderr)
            return 2
        print(f"[plant-bug:{args.plant_bug}] {plant_detail}", file=sys.stderr)

    results, summary = evaluate(fixtures, actual_by_id, selected_ids)

    for res in results:
        if res["passed"]:
            if not args.quiet:
                print(f"PASS {res['id']}")
            for warning in res["warnings"]:
                if not args.quiet:
                    print(f"  WARN {res['id']}: {warning}")
        else:
            print(f"FAIL {res['id']}: {'; '.join(res['messages'])}")
            for warning in res["warnings"]:
                print(f"  WARN {res['id']}: {warning}")

    for cid in summary["unknown_actual_cases"]:
        if not args.quiet:
            print(f"WARN unknown actual case ignored: {cid}")

    print(
        "Summary: total={total} passed={passed} failed={failed} missing={missing} "
        "unknown_actual={unknown}".format(
            total=summary["total"],
            passed=summary["passed"],
            failed=summary["failed"],
            missing=summary["missing"],
            unknown=len(summary["unknown_actual_cases"]),
        )
    )

    if args.json_report is not None:
        report: dict[str, Any] = {
            "schema": REPORT_SCHEMA,
            "actual_file": str(args.actual),
            "summary": summary,
            "results": results,
        }
        if args.plant_bug is not None:
            report["planted_bug"] = {"kind": args.plant_bug, "detail": plant_detail}
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.plant_bug is not None and summary["failed"] == 0:
        print(f"judge: CRITICAL: planted bug ({args.plant_bug}) escaped detection!", file=sys.stderr)
        return 3

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
