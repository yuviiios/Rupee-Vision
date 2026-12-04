"""Market analytics calculated from published fixings."""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS_PER_YEAR = 252


def returns(rates: pd.DataFrame) -> pd.DataFrame:
    """Calculate returns without treating missing observations as unchanged quotes."""
    return rates.pct_change(fill_method=None)


def indexed(rates: pd.DataFrame) -> pd.DataFrame:
    """Index to 100 on the first common observation in the selected window."""
    common = rates.dropna()
    if common.empty:
        return common
    return common.divide(common.iloc[0]).multiply(100)


def volatility(pct_returns: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Annualized standard deviation of the last N fixing returns, in percent."""
    return pct_returns.rolling(window, min_periods=window).std() * np.sqrt(SESSIONS_PER_YEAR) * 100


def convert(amount: float, source_inr: float, target_inr: float, shock_pct: float = 0) -> float:
    """Convert using INR per one unit for each leg and a shock to the source leg."""
    return amount * source_inr * (1 + shock_pct / 100) / target_inr
