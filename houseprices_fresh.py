"""A fresh, time-conscious solution for Kaggle House Prices.

Run from this folder after installing requirements.txt:
    python houseprices_fresh.py

The script creates fresh_results/ with score plots and writes
submission_fresh.csv. It removes two well-known extreme training outliers,
then learns all preprocessing inside each cross-validation fold.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import boxcox1p
from scipy.stats import skew

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

SEED = 42
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "fresh_results"
RESULTS_DIR.mkdir(exist_ok=True)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


class AmesFeatures(BaseEstimator, TransformerMixin):
    """Fold-fitted cleaning and house-specific feature engineering."""

    absence_categories = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
        "BsmtFinType2", "MasVnrType",
    ]
    zero_when_absent = [
        "GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1",
        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath",
        "BsmtHalfBath", "MasVnrArea",
    ]
    mode_columns = ["Electrical", "KitchenQual", "Exterior1st", "Exterior2nd", "SaleType"]
    quality_columns = [
        "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
        "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
    ]
    quality_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

    def fit(self, X, y=None):
        self.lot_frontage_by_neighborhood_ = (
            X.groupby("Neighborhood")["LotFrontage"].median().to_dict()
        )
        self.lot_frontage_median_ = X["LotFrontage"].median()
        subclass = X["MSSubClass"].astype(str)
        self.zoning_by_subclass_ = (
            X.groupby(subclass)["MSZoning"]
            .agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
            .to_dict()
        )
        self.zoning_mode_ = X["MSZoning"].mode().iloc[0]
        self.modes_ = {col: X[col].mode().iloc[0] for col in self.mode_columns}
        return self

    def transform(self, X):
        df = X.copy().drop(columns=["Id", "Utilities"], errors="ignore")

        for col in self.absence_categories:
            if col in df:
                df[col] = df[col].fillna("None")
        for col in self.zero_when_absent:
            if col in df:
                df[col] = df[col].fillna(0)

        df["LotFrontage"] = (
            df["LotFrontage"]
            .fillna(df["Neighborhood"].map(self.lot_frontage_by_neighborhood_))
            .fillna(self.lot_frontage_median_)
        )
        subclass = df["MSSubClass"].astype(str)
        df["MSZoning"] = (
            df["MSZoning"].fillna(subclass.map(self.zoning_by_subclass_))
            .fillna(self.zoning_mode_)
        )
        for col, mode in self.modes_.items():
            df[col] = df[col].fillna(mode)
        if "Functional" in df:
            df["Functional"] = df["Functional"].fillna("Typ")

        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBath"] = (
            df["FullBath"] + 0.5 * df["HalfBath"]
            + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
        )
        df["TotalPorchSF"] = (
            df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
            + df["ScreenPorch"] + df["WoodDeckSF"]
        )
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
        df["RemodelAge"] = df["YrSold"] - df["YearRemodAdd"]
        df["QualLogTotalSF"] = df["OverallQual"] * np.log1p(df["TotalSF"])
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        df["HasSecondFloor"] = (df["2ndFlrSF"] > 0).astype(int)

        for col in self.quality_columns:
            if col in df:
                df[col] = df[col].map(self.quality_map).fillna(0).astype(int)

        # These numbers are category labels, not measurements.
        for col in ["MSSubClass", "MoSold", "YrSold"]:
            df[col] = df[col].astype(str)

        categorical = df.select_dtypes(exclude="number").columns
        df[categorical] = df[categorical].fillna("None")

        return df


class SkewedNumericTransformer(BaseEstimator, TransformerMixin):
    """Box-Cox transform strongly skewed nonnegative numeric columns."""

    def __init__(self, threshold=0.75, lam=0.15):
        self.threshold = threshold
        self.lam = lam

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        skew_values = np.nan_to_num(skew(X, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        unique_counts = np.array([np.unique(X[:, i]).size for i in range(X.shape[1])])
        self.skewed_columns_ = np.flatnonzero(
            (np.abs(skew_values) > self.threshold) & (unique_counts > 2)
        )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if self.skewed_columns_.size:
            X[:, self.skewed_columns_] = boxcox1p(
                np.clip(X[:, self.skewed_columns_], 0, None), self.lam
            )
        return X


def make_pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("skew", SkewedNumericTransformer()),
        ("scale", RobustScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([
        ("features", AmesFeatures()),
        ("preprocess", preprocess),
        ("model", model),
    ])


def main():
    train_path, test_path = HERE / "train.csv", HERE / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Put train.csv and test.csv beside houseprices_fresh.py.")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    # These two labeled points are unusually large homes sold far below the
    # trend. They have a strong effect on this small dataset's log-price fit.
    known_outliers = (train["GrLivArea"] > 4000) & (train["SalePrice"] < 300000)
    print(f"Removing {int(known_outliers.sum())} extreme labeled training points.")
    train = train.loc[~known_outliers].reset_index(drop=True)
    test_ids = test["Id"].copy()
    y = np.log1p(train["SalePrice"].astype(float))
    X = train.drop(columns=["SalePrice"])
    X_test = test.copy()

    # Reserve a final validation slice for checking the blend. Grid search and
    # blend weights only see the development portion.
    X_dev, X_valid, y_dev, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )
    inner_cv = KFold(n_splits=4, shuffle=True, random_state=SEED)

    enet_search = GridSearchCV(
        make_pipeline(ElasticNet(max_iter=50000, tol=1e-4, random_state=SEED)),
        param_grid={
            "model__alpha": [0.0003, 0.0005, 0.0008],
            "model__l1_ratio": [0.85, 0.95],
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=1,
        refit=True,
    )
    print("Tuning ElasticNet (3-fold grid search)...", flush=True)
    enet_search.fit(X_dev, y_dev)
    print("Best ElasticNet:", enet_search.best_params_, flush=True)

    models = {
        "lasso": make_pipeline(Lasso(alpha=0.0005, max_iter=30000, random_state=SEED)),
        "elasticnet": enet_search.best_estimator_,
        "svr": make_pipeline(SVR(C=20, epsilon=0.008, gamma=0.0003)),
        "gradient_boosting": make_pipeline(GradientBoostingRegressor(
            n_estimators=3000, learning_rate=0.05, max_depth=4,
            max_features="sqrt", min_samples_leaf=15, min_samples_split=10,
            loss="huber", random_state=SEED,
        )),
        "xgboost": make_pipeline(XGBRegressor(
            n_estimators=2200, learning_rate=0.03, max_depth=3,
            min_child_weight=1.5, subsample=0.60, colsample_bytree=0.46,
            reg_alpha=0.46, reg_lambda=0.86, objective="reg:squarederror",
            random_state=SEED, n_jobs=4,
        )),
        "lightgbm": make_pipeline(LGBMRegressor(
            n_estimators=720, learning_rate=0.05, num_leaves=5,
            max_bin=55, feature_fraction=0.23, bagging_fraction=0.80,
            bagging_freq=5, min_child_samples=6,
            random_state=SEED, verbosity=-1, n_jobs=4,
        )),
        "kernel_ridge": make_pipeline(KernelRidge(
            alpha=0.6, kernel="polynomial", degree=2, coef0=2.5,
        )),
    }

    # Out-of-fold development predictions are used to fit blend weights.
    # Validation labels remain untouched until the final score is calculated.
    oof = {}
    valid_preds = {}
    cv_scores = {}
    for name, estimator in models.items():
        print(f"Cross-validating {name}...", flush=True)
        oof[name] = cross_val_predict(estimator, X_dev, y_dev, cv=inner_cv, n_jobs=1)
        cv_scores[name] = rmse(y_dev, oof[name])
        fitted = estimator.fit(X_dev, y_dev)
        valid_preds[name] = fitted.predict(X_valid)
        print(
            f"  development OOF RMSE={cv_scores[name]:.5f}; "
            f"holdout RMSE={rmse(y_valid, valid_preds[name]):.5f}",
            flush=True,
        )

    names = list(models)
    meta_train = np.column_stack([oof[n] for n in names])
    meta_valid = np.column_stack([valid_preds[n] for n in names])
    weights, _ = nnls(meta_train, y_dev.to_numpy())
    if weights.sum() == 0:
        weights = np.ones(len(names))
    weights = weights / weights.sum()
    holdout_blend = meta_valid @ weights
    holdout_score = rmse(y_valid, holdout_blend)
    print("Blend weights:", {n: round(float(w), 3) for n, w in zip(names, weights)})
    print(f"Held-out blend RMSLE: {holdout_score:.5f}")

    # Charts make the validation result and fit quality presentation-ready.
    labels = names + ["blend (holdout)"]
    cv_values = [cv_scores[n] for n in names]
    valid_values = [rmse(y_valid, valid_preds[n]) for n in names] + [holdout_score]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(positions[:-1] - 0.19, cv_values, width=0.38,
           color="#4C72B0", label="4-fold OOF on development set")
    ax.bar(positions + 0.19, valid_values, width=0.38,
           color=["#55A868"] * len(names) + ["#C44E52"], label="untouched holdout")
    ax.set_xticks(positions, labels, rotation=20, ha="right")
    ax.set_ylabel("RMSE of log1p(SalePrice)  (lower is better)")
    ax.set_title("Model comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "01_model_scores.png", dpi=170)
    plt.close(fig)

    actual = np.expm1(y_valid.to_numpy())
    predicted = np.expm1(holdout_blend)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.scatter(actual, predicted, s=18, alpha=0.55, color="#4C72B0")
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(limits, limits, "r--", lw=1)
    ax.set_xlabel("Actual SalePrice ($)")
    ax.set_ylabel("Predicted SalePrice ($)")
    ax.set_title(f"Held-out predictions (RMSLE {holdout_score:.4f})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "02_holdout_predictions.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.hist(train["SalePrice"], bins=45, color="#4C72B0", alpha=0.75)
    ax.set_xlabel("SalePrice ($)")
    ax.set_ylabel("Number of houses")
    ax.set_title("Training target distribution")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "03_target_distribution.png", dpi=170)
    plt.close(fig)

    # Refit on all labeled rows and write a fresh submission without replacing
    # any existing submission file.
    test_predictions = {}
    for name, estimator in models.items():
        print(f"Fitting final {name} on all training rows...", flush=True)
        estimator.fit(X, y)
        test_predictions[name] = estimator.predict(X_test)
    test_matrix = np.column_stack([test_predictions[n] for n in names])
    final_log_price = test_matrix @ weights
    submission = pd.DataFrame({
        "Id": test_ids,
        "SalePrice": np.expm1(np.clip(final_log_price, 0, None)),
    })
    output_path = HERE / "submission_fresh.csv"
    submission.to_csv(output_path, index=False)

    pd.DataFrame({
        "model": names + ["blend_holdout"],
        "development_oof_rmse": [cv_scores[n] for n in names] + [np.nan],
        "holdout_rmse": [rmse(y_valid, valid_preds[n]) for n in names] + [holdout_score],
        "blend_weight": [float(w) for w in weights] + [np.nan],
    }).to_csv(RESULTS_DIR / "scores.csv", index=False)
    print(f"Saved {output_path}")
    print(f"Saved score plots and scores to {RESULTS_DIR}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
    main()
