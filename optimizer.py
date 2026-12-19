"""Portfolio optimisation core: CSV parsing, robust estimation and the optimiser.

The service solves a *risk-budgeted Markowitz problem*::

    maximise    mu' w
    subject to  sum(w) = 1
                0 <= w_i <= max_weight
                sqrt(w' Sigma w) <= risk_level        (annualised volatility)

where ``mu`` and ``Sigma`` are *shrinkage* estimates (see ``ledoit_wolf_covariance`` and
``shrink_means``) rather than raw sample moments, because the raw ones make a
return-maximiser chase estimation noise.

Everything here is pure NumPy/SciPy and free of any web concerns so it can be unit
tested in isolation (see ``tests/``).
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252
MIN_OBSERVATIONS = 30
MIN_ASSETS = 2
WEIGHT_EPS = 1e-6  # weights below this are reported as exactly zero
CONSTRAINT_TOL = 1e-6  # tolerance when validating solver output

_DATE_HEADERS = {"", "date", "fecha", "dia", "día", "day", "time", "timestamp", "datetime", "index"}
_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-"}


class InputError(ValueError):
    """The uploaded file or the parameters are malformed."""


class InfeasibleError(ValueError):
    """Inputs are valid, but no portfolio satisfies every constraint."""

    def __init__(self, message: str, min_achievable_risk: float | None = None) -> None:
        super().__init__(message)
        self.min_achievable_risk = min_achievable_risk


class SolverError(RuntimeError):
    """The numerical solver failed on a problem that should be feasible."""


@dataclass(frozen=True)
class OptimizationResult:
    weights: dict[str, float]
    expected_return: float  # annualised, from the shrunk mean estimate
    volatility: float  # annualised
    risk_constraint_binding: bool
    covariance_shrinkage: float
    mean_shrinkage: float
    n_observations: int
    n_assets: int


# --------------------------------------------------------------------------- parsing


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _to_float(cell: str, row: int, ticker: str, decimal_comma: bool) -> float:
    token = cell.strip()
    if token.lower() in _MISSING_TOKENS:
        return math.nan
    if decimal_comma:
        token = token.replace(",", ".")
    try:
        value = float(token)
    except ValueError as exc:
        raise InputError(f"Row {row}, column '{ticker}': '{cell}' is not a number.") from exc
    if not math.isfinite(value):
        raise InputError(f"Row {row}, column '{ticker}': infinite values are not allowed.")
    return value


def parse_returns_csv(raw: bytes) -> tuple[list[str], np.ndarray]:
    """Parse a CSV of daily returns (header = tickers) into ``(tickers, T x N array)``.

    * An optional leading date column is detected and ignored (header ``date``/``fecha``,
      an empty header, or any first column that is not numeric).
    * ``,`` ``;`` and tab delimiters are accepted; with ``;`` a decimal comma is allowed.
    * Returns are *simple daily returns in decimals* (0.01 means +1%).
    * Rows containing a missing value are dropped (listwise deletion).
    """
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError("The file must be UTF-8 encoded text.") from exc

    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise InputError("The CSV needs a header with tickers and at least one row of returns.")

    delimiter = max(",;\t", key=lines[0].count)
    rows = list(csv.reader(lines, delimiter=delimiter))
    header = [h.strip() for h in rows[0]]
    body = rows[1:]

    decimal_comma = delimiter == ";"

    def looks_numeric(cell: str) -> bool:
        token = cell.strip().replace(",", ".") if decimal_comma else cell.strip()
        return _is_number(token) or token.lower() in _MISSING_TOKENS

    has_date_column = header[0].lower() in _DATE_HEADERS or not all(
        looks_numeric(r[0]) for r in body if r
    )
    first = 1 if has_date_column else 0

    tickers = header[first:]
    if len(tickers) < MIN_ASSETS:
        raise InputError(f"At least {MIN_ASSETS} assets (ticker columns) are required.")
    if any(not t for t in tickers):
        raise InputError("The header contains an empty ticker name.")
    duplicated = sorted({t for t in tickers if tickers.count(t) > 1})
    if duplicated:
        raise InputError(f"Duplicated tickers in header: {', '.join(duplicated)}.")

    data = np.empty((len(body), len(tickers)))
    for i, row in enumerate(body):
        if len(row) != len(header):
            raise InputError(f"Row {i + 2} has {len(row)} fields, expected {len(header)}.")
        for j, cell in enumerate(row[first:]):
            data[i, j] = _to_float(cell, i + 2, tickers[j], decimal_comma)

    data = data[~np.isnan(data).any(axis=1)]
    if data.shape[0] < MIN_OBSERVATIONS:
        raise InputError(
            f"At least {MIN_OBSERVATIONS} complete rows are required; found {data.shape[0]}."
        )
    if (data <= -1.0).any():
        raise InputError(
            "Daily returns must be decimals greater than -1 (e.g. 0.01 for +1%), not percentages."
        )
    return tickers, data


# ------------------------------------------------------------------------ estimation


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards ``mu * I``.

    Returns ``(covariance, shrinkage_intensity)``. The shrunk matrix is always positive
    definite, even when there are fewer observations than assets.
    """
    t, n = returns.shape
    x = returns - returns.mean(axis=0)
    sample = x.T @ x / t
    trace = np.trace(sample)
    mu = trace / n

    x2 = x**2
    delta = ((x.T @ x) ** 2).sum() / t**2
    beta = (x2.T @ x2).sum()
    beta = (beta / t - delta) / (n * t)
    delta = (delta - 2.0 * mu * trace + n * mu**2) / n
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    cov = (1.0 - shrinkage) * sample + shrinkage * mu * np.eye(n)
    return cov, float(shrinkage)


def shrink_means(mean: np.ndarray, cov: np.ndarray, t: int) -> tuple[np.ndarray, float]:
    """Bayes-Stein (Jorion 1986) shrinkage of the mean vector towards the minimum-variance mean.

    ``mean`` and ``cov`` must be expressed in the same (daily) units and ``t`` is the number
    of observations. Returns ``(shrunk_mean, shrinkage_intensity)``.
    """
    n = mean.shape[0]
    ones = np.ones(n)
    try:
        inv_ones, inv_mean = np.linalg.solve(cov, np.column_stack([ones, mean])).T
    except np.linalg.LinAlgError as exc:
        raise InputError("The covariance matrix is singular (constant or duplicated series).") from exc
    grand_mean = float(inv_ones @ mean / inv_ones.sum())
    diff = mean - grand_mean
    quad = float(diff @ np.linalg.solve(cov, diff))
    intensity = (n + 2) / ((n + 2) + t * quad)
    return (1.0 - intensity) * mean + intensity * grand_mean * ones, float(intensity)


# ----------------------------------------------------------------------- optimisation


def _equal_sum_constraint(n: int) -> dict:
    return {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}


def _min_variance_weights(cov: np.ndarray, max_weight: float) -> np.ndarray:
    n = cov.shape[0]
    scaled = cov / np.mean(np.diag(cov))  # O(1) scale keeps SLSQP well conditioned
    result = minimize(
        lambda w: w @ scaled @ w,
        np.full(n, 1.0 / n),  # feasible because n * max_weight >= 1
        jac=lambda w: 2.0 * scaled @ w,
        bounds=[(0.0, max_weight)] * n,
        constraints=[_equal_sum_constraint(n)],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not result.success:
        raise SolverError(f"Minimum-variance solve failed: {result.message}")
    return np.clip(result.x, 0.0, max_weight)


def _max_return_weights(mu: np.ndarray, max_weight: float) -> np.ndarray:
    """Exact solution of the LP ``max mu'w`` over the capped simplex: fill the best assets first."""
    w = np.zeros(mu.shape[0])
    remaining = 1.0
    for i in np.argsort(-mu, kind="stable"):
        w[i] = min(max_weight, remaining)
        remaining -= w[i]
        if remaining <= 1e-15:
            break
    return w


def _volatility(w: np.ndarray, cov: np.ndarray) -> float:
    return float(math.sqrt(max(w @ cov @ w, 0.0)))


def _finalise(w: np.ndarray, max_weight: float) -> np.ndarray:
    """Drop numerical dust and make the weights sum to exactly 1 without breaking the cap."""
    w = np.clip(w, 0.0, max_weight)
    w[w < WEIGHT_EPS] = 0.0
    residual = 1.0 - w.sum()
    if residual > 0:  # give the residual to the asset with the most head-room
        i = int(np.argmax(np.where(w > 0, max_weight - w, -np.inf)))
        w[i] += residual
    elif residual < 0:  # take it from the largest position
        w[int(np.argmax(w))] += residual
    return w


def optimize_portfolio(
    tickers: list[str], returns: np.ndarray, risk_level: float, max_weight: float
) -> OptimizationResult:
    """Return the max-expected-return long-only portfolio within the risk and weight limits.

    ``risk_level`` is the maximum *annualised volatility* (0.15 = 15%); ``max_weight`` caps
    every position (0.15 = 15%).
    """
    if not (math.isfinite(risk_level) and risk_level > 0):
        raise InputError("risk_level must be a positive number (annualised volatility, 0.15 = 15%).")
    if not (math.isfinite(max_weight) and 0 < max_weight <= 1):
        raise InputError("max_weight must be in (0, 1].")

    t, n = returns.shape
    if n * max_weight < 1.0 - 1e-12:
        raise InfeasibleError(
            f"max_weight={max_weight} is too small for {n} assets: "
            f"it must be at least {1.0 / n:.6f} for the weights to sum to 1."
        )

    cov_daily, cov_shrinkage = ledoit_wolf_covariance(returns)
    if np.trace(cov_daily) <= 0:
        raise InputError("All series are constant: the portfolio risk cannot be estimated.")
    mean_daily, mean_shrinkage = shrink_means(returns.mean(axis=0), cov_daily, t)
    mu = mean_daily * TRADING_DAYS
    cov = cov_daily * TRADING_DAYS

    # 1) Is the risk budget attainable at all?  The minimum-variance portfolio is the safest one.
    w_min_var = _min_variance_weights(cov, max_weight)
    min_risk = _volatility(w_min_var, cov)
    if min_risk > risk_level * (1.0 + 1e-9):
        raise InfeasibleError(
            f"risk_level={risk_level} is below the minimum achievable volatility "
            f"({min_risk:.6f}) for these assets and max_weight.",
            min_achievable_risk=min_risk,
        )

    # 2) If the highest-return portfolio already fits in the budget it is the exact optimum.
    w_best = _max_return_weights(mu, max_weight)
    if _volatility(w_best, cov) <= risk_level:
        w, binding = w_best, False
    else:
        # 3) Otherwise the budget binds: solve the convex programme from a feasible start.
        budget = risk_level**2
        mu_scaled = mu / max(float(np.abs(mu).max()), 1e-12)
        result = minimize(
            lambda w: -mu_scaled @ w,
            w_min_var,
            jac=lambda w: -mu_scaled,
            bounds=[(0.0, max_weight)] * n,
            constraints=[
                _equal_sum_constraint(n),
                {
                    "type": "ineq",
                    "fun": lambda w: 1.0 - w @ cov @ w / budget,
                    "jac": lambda w: -2.0 * (cov @ w) / budget,
                },
            ],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        w, binding = result.x, True
        within_budget = _volatility(np.clip(w, 0, max_weight), cov) <= risk_level * (1 + CONSTRAINT_TOL)
        if not (result.success or within_budget) or not np.isfinite(w).all():
            raise SolverError(f"Optimisation failed: {result.message}")

    w = _finalise(w, max_weight)
    volatility = _volatility(w, cov)
    if volatility > risk_level * (1.0 + CONSTRAINT_TOL) or abs(w.sum() - 1.0) > CONSTRAINT_TOL:
        raise SolverError("The solver returned a portfolio that violates the constraints.")

    order = np.argsort(-w, kind="stable")
    weights = {tickers[i]: float(w[i]) for i in order if w[i] > 0}
    return OptimizationResult(
        weights=weights,
        expected_return=float(mu @ w),
        volatility=volatility,
        risk_constraint_binding=binding,
        covariance_shrinkage=cov_shrinkage,
        mean_shrinkage=mean_shrinkage,
        n_observations=t,
        n_assets=n,
    )
