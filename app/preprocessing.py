import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

LATE = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
CLIP = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]
RAW = [
    "RevolvingUtilizationOfUnsecuredLines", "age", LATE[0], "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", LATE[1], "NumberRealEstateLoansOrLines", LATE[2],
    "NumberOfDependents",
]
FEATURES = RAW + ["late_code_flag", "income_missing", "dependents_missing"]


class CreditPreprocessor(BaseEstimator, TransformerMixin):
    """Коды 96/98 и age<=0 -> NaN, три флага, обрезка по p99 (граница по train)."""

    def fit(self, X, y=None):
        X = self._clean(pd.DataFrame(X)[RAW])
        self.p99_ = {c: float(X[c].quantile(0.99)) for c in CLIP}
        return self

    def transform(self, X):
        raw = pd.DataFrame(X)[RAW].astype("float64")
        out = self._clean(raw)
        out["late_code_flag"] = raw[LATE].isin([96, 98]).any(axis=1).astype(float)
        out["income_missing"] = out["MonthlyIncome"].isna().astype(float)
        out["dependents_missing"] = out["NumberOfDependents"].isna().astype(float)
        for c, cap in self.p99_.items():
            out[c] = out[c].clip(upper=cap)
        return out[FEATURES].to_numpy()

    @staticmethod
    def _clean(df):
        df = df.astype("float64").copy()
        for c in LATE:
            df[c] = df[c].where(~df[c].isin([96, 98]), np.nan)
        df["age"] = df["age"].where(df["age"] > 0, np.nan)
        return df