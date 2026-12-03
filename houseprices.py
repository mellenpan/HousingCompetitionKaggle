"""
House Prices - Advanced Regression Techniques (v2, course-style pipeline)

What's new compared to v1:
  * All preprocessing lives inside scikit-learn Pipelines, so statistics
    (medians, modes, skew, scaling, encoding) are learned on the training
    folds only. This avoids data leakage in cross-validation.
  * Matplotlib figures for your presentation, saved to ./figures
  * A small PyTorch MLP (optional) to compare deep learning vs. classic ML
  * Honest blend score from out-of-fold predictions

Run:  python house_prices_v2.py
Needs train.csv and test.csv in the same folder as this script.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt

from scipy.stats import skew
from scipy.special import boxcox1p
from scipy.optimize import nnls

from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR


try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

SEED = 42
USE_MLP_IN_BLEND = False  # the MLP is scored and plotted, but kept out of the final blend

# ------------------------------------------------------------------ paths
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:  # running in a notebook
    SCRIPT_DIR = Path.cwd()

KAGGLE_DIR = Path("/kaggle/input/house-prices-advanced-regression-techniques")
if (SCRIPT_DIR / "train.csv").exists():
    DATA_DIR = SCRIPT_DIR
elif KAGGLE_DIR.exists():
    DATA_DIR = KAGGLE_DIR
else:
    DATA_DIR = Path.cwd()

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else SCRIPT_DIR
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ load
train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
test_ids = test_raw["Id"]

# ------------------------------------------------------------------ outliers
outlier_mask = (train_raw["GrLivArea"] > 4000) & (train_raw["SalePrice"] < 300000)
train = train_raw[~outlier_mask].reset_index(drop=True)

y = np.log1p(train["SalePrice"])
X = train.drop(columns=["SalePrice", "Id"])
X_test = test_raw.drop(columns=["Id"])
print(f"Train: {X.shape}, Test: {X_test.shape}, outliers removed: {int(outlier_mask.sum())}")

# ------------------------------------------------------------------ EDA figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(train["SalePrice"], bins=50, color="#4C72B0")
axes[0].set_title("SalePrice (raw): right-skewed")
axes[0].set_xlabel("SalePrice ($)")
axes[1].hist(y, bins=50, color="#55A868")
axes[1].set_title("log1p(SalePrice): much closer to normal")
axes[1].set_xlabel("log1p(SalePrice)")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(train_raw.loc[~outlier_mask, "GrLivArea"],
           train_raw.loc[~outlier_mask, "SalePrice"], s=10, alpha=0.5, label="kept")
ax.scatter(train_raw.loc[outlier_mask, "GrLivArea"],
           train_raw.loc[outlier_mask, "SalePrice"], s=60, color="red",
           edgecolor="k", label="removed outliers")
ax.set_xlabel("GrLivArea (sq ft)")
ax.set_ylabel("SalePrice ($)")
ax.set_title("Two huge, cheap houses distort linear models")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "02_outliers.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ preprocessing
NONE_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]
ZERO_COLS = [
    "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
]
MODE_COLS = ["Electrical", "KitchenQual", "Exterior1st", "Exterior2nd", "SaleType"]
QUAL_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
]
QUAL_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}


class HouseFeatures(BaseEstimator, TransformerMixin):
    """Cleaning + feature engineering. Fill values are learned in fit()."""

    def fit(self, X, y=None):
        msub = X["MSSubClass"].astype(str)
        self.lot_by_hood_ = X.groupby("Neighborhood")["LotFrontage"].median().to_dict()
        self.lot_overall_ = X["LotFrontage"].median()
        self.zoning_by_sub_ = (
            X.groupby(msub)["MSZoning"]
            .agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
            .to_dict()
        )
        self.zoning_overall_ = X["MSZoning"].mode().iloc[0]
        self.modes_ = {c: X[c].mode().iloc[0] for c in MODE_COLS}
        return self

    def transform(self, X):
        df = X.copy()
        df = df.drop(columns=["Utilities"], errors="ignore")

        # missing values
        for c in NONE_COLS:
            df[c] = df[c].fillna("None")
        for c in ZERO_COLS:
            df[c] = df[c].fillna(0)
        df["LotFrontage"] = (
            df["LotFrontage"]
            .fillna(df["Neighborhood"].map(self.lot_by_hood_))
            .fillna(self.lot_overall_)
        )
        msub = df["MSSubClass"].astype(str)
        df["MSZoning"] = (
            df["MSZoning"].fillna(msub.map(self.zoning_by_sub_)).fillna(self.zoning_overall_)
        )
        df["Functional"] = df["Functional"].fillna("Typ")
        for c, mode in self.modes_.items():
            df[c] = df[c].fillna(mode)

        # engineered features
        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBath"] = (
            df["FullBath"] + 0.5 * df["HalfBath"]
            + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
        )
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
        df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
        df["TotalPorchSF"] = (
            df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
            + df["ScreenPorch"] + df["WoodDeckSF"]
        )
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)

        # ordinal quality ratings -> numbers
        for c in QUAL_COLS:
            df[c] = df[c].map(QUAL_MAP).fillna(0).astype(int)

        # numeric codes that are really categories
        for c in ["MSSubClass", "MoSold", "YrSold"]:
            df[c] = df[c].astype(str)

        # any leftover missing categoricals
        cat_cols = df.select_dtypes(exclude="number").columns
        df[cat_cols] = df[cat_cols].fillna("None")
        return df


class SkewFixer(BaseEstimator, TransformerMixin):
    """Box-Cox (lambda=0.15) on columns whose skew exceeds a threshold (learned in fit)."""

    def __init__(self, threshold=0.75, lam=0.15):
        self.threshold = threshold
        self.lam = lam

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        skews = np.nan_to_num(skew(X, axis=0))
        n_unique = np.array([len(np.unique(X[:, i])) for i in range(X.shape[1])])
        self.idx_ = np.where((np.abs(skews) > self.threshold) & (n_unique > 2))[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        X[:, self.idx_] = boxcox1p(np.clip(X[:, self.idx_], 0, None), self.lam)
        return X


def make_pipeline_for(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("skew", SkewFixer()),
        ("scale", RobustScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prep = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("features", HouseFeatures()), ("prep", prep), ("model", model)])


# ------------------------------------------------------------------ PyTorch MLP (sklearn-compatible)
if HAVE_TORCH:
    class TorchMLP(BaseEstimator, RegressorMixin):
        """Small feed-forward network for tabular regression."""

        def __init__(self, hidden=128, dropout=0.2, epochs=150, lr=1e-3,
                     weight_decay=1e-3, batch_size=64, seed=SEED):
            self.hidden = hidden
            self.dropout = dropout
            self.epochs = epochs
            self.lr = lr
            self.weight_decay = weight_decay
            self.batch_size = batch_size
            self.seed = seed

        @staticmethod
        def _prep(X):
            return np.clip(np.asarray(X, dtype=np.float32), -10, 10)

        def fit(self, X, y):
            torch.manual_seed(self.seed)
            X = self._prep(X)
            y = np.asarray(y, dtype=np.float32)
            self.y_mean_, self.y_std_ = float(y.mean()), float(y.std())
            Xt = torch.tensor(X)
            yt = torch.tensor((y - self.y_mean_) / self.y_std_).unsqueeze(1)

            self.model_ = nn.Sequential(
                nn.Linear(X.shape[1], self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.hidden // 2), nn.ReLU(),
                nn.Linear(self.hidden // 2, 1),
            )
            opt = torch.optim.AdamW(
                self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            loss_fn = nn.MSELoss()
            n = len(Xt)
            for _ in range(self.epochs):
                self.model_.train()
                perm = torch.randperm(n)
                for i in range(0, n, self.batch_size):
                    idx = perm[i:i + self.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                    loss.backward()
                    opt.step()
            return self

        def predict(self, X):
            self.model_.eval()
            with torch.no_grad():
                out = self.model_(torch.tensor(self._prep(X))).squeeze(1).numpy()
            return out * self.y_std_ + self.y_mean_
else:
    print("PyTorch not installed: skipping the MLP (pip install torch to enable it).")

# ------------------------------------------------------------------ models
models = {
    "lasso": Lasso(alpha=0.0005, random_state=SEED, max_iter=20000),
    "enet": ElasticNet(alpha=0.0005, l1_ratio=0.9, random_state=SEED, max_iter=20000),
    "gboost": GradientBoostingRegressor(
        n_estimators=3000, learning_rate=0.05, max_depth=4, max_features="sqrt",
        min_samples_leaf=15, min_samples_split=10, loss="huber", random_state=SEED,
    ),
    "xgb": XGBRegressor(
        n_estimators=2200, learning_rate=0.03, max_depth=3, min_child_weight=1.5,
        subsample=0.6, colsample_bytree=0.46, reg_alpha=0.46, reg_lambda=0.86,
        random_state=SEED, n_jobs=-1,
    ),
    "lgbm": LGBMRegressor(
        n_estimators=720, learning_rate=0.05, num_leaves=5, max_bin=55,
        bagging_fraction=0.8, bagging_freq=5, feature_fraction=0.23,
        min_data_in_leaf=6, random_state=SEED, verbose=-1,
    ),
}
models["kridge"] = KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5)
models["svr"] = SVR(C=20, epsilon=0.008, gamma=0.0003)


if HAVE_TORCH:
    models["mlp"] = TorchMLP()

# ------------------------------------------------------------------ cross-validation (out-of-fold predictions)
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof = {}
scores = {}
for name, model in models.items():
    print(f"Cross-validating {name}...", flush=True)
    oof[name] = cross_val_predict(make_pipeline_for(model), X, y, cv=kf)
    scores[name] = rmse(y, oof[name])
    print(f"  {name:8s} CV RMSE: {scores[name]:.4f}")



BLEND_NAMES = ["lasso", "enet", "gboost", "xgb", "lgbm", "kridge", "svr"]

A = np.column_stack([oof[n] for n in BLEND_NAMES])
w, _ = nnls(A, y.values)
w /= w.sum()
weights = dict(zip(BLEND_NAMES, w))
print("Blend weights:", {k: round(v, 3) for k, v in weights.items()})

def blend(preds):
    return sum(weights[n] * preds[n] for n in BLEND_NAMES)

oof_blend = blend(oof)
scores["blend"] = rmse(y, oof_blend)
print(f"  {'blend':8s} CV RMSE: {scores['blend']:.4f}")

# ------------------------------------------------------------------ results figures
order = sorted(scores, key=scores.get)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
colors = ["#C44E52" if n == "blend" else "#4C72B0" for n in order]
bars = ax.bar(order, [scores[n] for n in order], color=colors)
ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=9)
ax.set_ylabel("CV RMSE on log(price)  (lower is better)")
ax.set_title("5-fold CV score by model")
ax.set_ylim(min(scores.values()) * 0.9, max(scores.values()) * 1.05)
fig.tight_layout()
fig.savefig(FIG_DIR / "03_cv_scores.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y, oof_blend, s=10, alpha=0.5)
lims = [min(y.min(), oof_blend.min()), max(y.max(), oof_blend.max())]
ax.plot(lims, lims, "r--", lw=1)
ax.set_xlabel("Actual log1p(SalePrice)")
ax.set_ylabel("Predicted (out-of-fold blend)")
ax.set_title("Predicted vs. actual")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_pred_vs_actual.png", dpi=150)
plt.close(fig)
print(f"Figures saved to {FIG_DIR}")

# ------------------------------------------------------------------ final fit + submission
test_preds = {}
for name, model in models.items():
    pipe = make_pipeline_for(model).fit(X, y)
    test_preds[name] = pipe.predict(X_test)

final = blend(test_preds)
if USE_MLP_IN_BLEND and "mlp" in test_preds:
    final = 0.9 * final + 0.1 * test_preds["mlp"]

submission = pd.DataFrame({"Id": test_ids, "SalePrice": np.expm1(final)})
out_path = OUT_DIR / "submission.csv"
submission.to_csv(out_path, index=False)
print(f"Saved {out_path}")