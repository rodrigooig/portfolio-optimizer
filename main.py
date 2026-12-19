"""HTTP layer of the portfolio optimisation service (FastAPI)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

from optimizer import (
    InfeasibleError,
    InputError,
    SolverError,
    optimize_portfolio,
    parse_returns_csv,
)

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Vercel rejects request bodies above 4.5 MB anyway

logger = logging.getLogger("portfolio-optimizer")

app = FastAPI(
    title="Portfolio Optimizer",
    version="1.0.0",
    description=(
        "Risk-budgeted Markowitz optimiser: maximises expected return subject to a cap on "
        "annualised volatility and a cap per asset, using Ledoit-Wolf and Bayes-Stein "
        "shrinkage estimators. See the README for the method and its trade-offs."
    ),
)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "service": "portfolio-optimizer",
        "endpoint": "POST /optimize-portfolio (multipart/form-data: file, risk_level, max_weight)",
        "docs": "/docs",
    }


@app.get("/health", include_in_schema=False)
def health() -> dict:
    return {"status": "ok"}


@app.post(
    "/optimize-portfolio",
    summary="Estimate the optimal portfolio from daily returns",
    responses={
        413: {"description": "File larger than 4 MB"},
        422: {"description": "Malformed CSV/parameters, or constraints that cannot be satisfied"},
    },
)
def optimize_portfolio_endpoint(
    file: Annotated[
        UploadFile,
        File(description="CSV of daily returns (decimals). Header = tickers; optional date column."),
    ],
    risk_level: Annotated[
        float,
        Form(
            gt=0,
            allow_inf_nan=False,
            description="Maximum annualised volatility of the portfolio (0.15 = 15%).",
        ),
    ],
    max_weight: Annotated[
        float,
        Form(gt=0, le=1, allow_inf_nan=False, description="Maximum weight per asset (0.15 = 15%)."),
    ],
    details: Annotated[
        bool, Query(description="Also return risk/return metrics and estimator diagnostics.")
    ] = False,
) -> dict:
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file exceeds the 4 MB limit.")

    try:
        tickers, returns = parse_returns_csv(raw)
        result = optimize_portfolio(tickers, returns, risk_level, max_weight)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InfeasibleError as exc:
        detail: dict = {"message": str(exc)}
        if exc.min_achievable_risk is not None:
            detail["min_achievable_risk"] = exc.min_achievable_risk
        raise HTTPException(status_code=422, detail=detail) from exc
    except SolverError as exc:
        logger.exception("solver failure")
        raise HTTPException(status_code=500, detail="The optimiser failed; please retry.") from exc

    logger.info(
        "optimised %d assets x %d obs -> %d positions, vol=%.4f binding=%s",
        result.n_assets,
        result.n_observations,
        len(result.weights),
        result.volatility,
        result.risk_constraint_binding,
    )
    body: dict = {"optimal_portfolio": result.weights}
    if details:
        body["details"] = {
            "expected_return_annualised": result.expected_return,
            "volatility_annualised": result.volatility,
            "risk_constraint_binding": result.risk_constraint_binding,
            "covariance_shrinkage": result.covariance_shrinkage,
            "mean_shrinkage": result.mean_shrinkage,
            "n_observations": result.n_observations,
            "n_assets": result.n_assets,
        }
    return body
