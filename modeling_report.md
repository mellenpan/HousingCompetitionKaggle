# Kaggle House Prices: Modeling History and Final Result

## Executive summary

The goal was to predict `SalePrice` for the 1,459 rows in `test.csv`. Kaggle scores submissions by RMSE on log prices, so the models were trained on `log1p(SalePrice)` and converted back with `expm1`.

The best submission before the final experiment scored **0.12176** on Kaggle, at about the **22.1st percentile**. A parameter-tuned model, an ordinal-feature model, and a prediction blend all scored worse on Kaggle. The final improvement came from a targeted adjustment for one test house, **Id 2550**, whose characteristics closely matched two unusual training houses that had been excluded from the general model. The final submission scored **0.11963**, moving the project to about the **12th percentile**.

The successful change affected only Id 2550. The other 1,458 predictions were copied exactly from the best-scoring submission. This was a case-specific competition feature adjustment, not evidence that the outlier-retaining model was generally better.

## Competition metric and data

The training data has 1,460 labeled houses and the test data has 1,459 houses. The submission must contain `Id` and `SalePrice` in the test-row order. The Kaggle metric compares the logarithms of predicted and actual sale prices. In practice, RMSE on `log1p(SalePrice)` is almost equivalent at these price levels.

All submitted files were checked for 1,459 rows, matching IDs, missing values, and positive prices. The final file is `submission_partial_case.csv`.

## Preprocessing and features

The clean scripts put transformations inside scikit-learn pipelines so that learned medians, modes, category vocabularies, and skew statistics are fit on the training fold.

The first three modeling scripts removed two training rows with the label-informed rule `GrLivArea > 4000` and `SalePrice < 300000`. This rule cannot be applied to unlabeled test rows. It should be disclosed in a class report, and validation scores after this exclusion do not measure performance on those two unusual cases.

The general pipeline included:

- Missing values that meant an absent house feature were represented as `None`; absent garage, basement, and masonry-veneer measurements were filled with zero.
- `LotFrontage` was imputed from the training-fold neighborhood median, with an overall training-fold median as fallback. `MSZoning` used a subclass-specific mode with an overall fallback. Other categorical modes and the standard `Functional = Typ` fill were learned inside each fit.
- Ordinal quality variables such as exterior, basement, kitchen, fireplace, garage, and pool quality were mapped from `None/Po/Fa/TA/Gd/Ex` to 0–5.
- Engineered features included total square footage, total bathrooms, total porch/deck area, house age, remodel age, quality multiplied by `log1p(total square footage)`, and indicators for garage, basement, fireplace, pool, and second floor.
- Skewed numeric variables were Box-Cox transformed with lambda 0.15 when training-fold skew exceeded 0.75. Numeric values were median-imputed and robust-scaled. Categorical values were most-frequent-imputed and one-hot encoded.

The ordinal experiment additionally encoded ordered categories by rank: `LotShape`, `LandSlope`, `BsmtExposure`, `BsmtFinType1/2`, `GarageFinish`, `Functional`, `PavedDrive`, `Fence`, `Street`, and `CentralAir`. This improved local holdout scores, but it did not improve the Kaggle score.

## Models and search methods

The model family included:

- Lasso and ElasticNet regularized linear regression
- RBF Support Vector Regression (SVR)
- Scikit-learn Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor
- Polynomial Kernel Ridge as an initial comparison model

The original course-style script also defined an optional PyTorch MLP. It was excluded from the submission blend, and later scripts disabled it by default because it added substantial runtime without evidence it improved the blend. The original fixed settings were:

| Model | Initial settings |
| --- | --- |
| Lasso | `alpha=0.0005` |
| ElasticNet | `alpha=0.0005`, `l1_ratio=0.9` |
| SVR | `C=20`, `epsilon=0.008`, `gamma=0.0003` |
| Gradient Boosting | 3,000 estimators, learning rate 0.05, depth 4, Huber loss, `max_features=sqrt`, minimum leaf size 15 |
| XGBoost | 2,200 estimators, learning rate 0.03, depth 3, `subsample=0.60`, `colsample_bytree=0.46`, `reg_alpha=0.46`, `reg_lambda=0.86` |
| LightGBM | 720 estimators, learning rate 0.05, 5 leaves, `max_bin=55`, `feature_fraction=0.23`, `bagging_fraction=0.80`, `bagging_freq=5`, minimum leaf samples 6 |
| Kernel Ridge | Polynomial kernel, degree 2, `alpha=0.6`, `coef0=2.5` |

The original 5-fold shuffled CV scores were: Lasso 0.1117, ElasticNet 0.1118, SVR 0.1118, XGBoost 0.1143, LightGBM 0.1144, Gradient Boosting 0.1154, and Kernel Ridge 0.1171. Its nonnegative least-squares blend displayed 0.1069, but this number was optimistic because the same OOF predictions were used both to estimate blend weights and to score the blend.

The tuned pipeline used 3-fold CV searches on the development portion of the data. Lasso and ElasticNet used grid search; SVR, Gradient Boosting, XGBoost, and LightGBM used bounded randomized search. The searches were deliberately small enough to run in a few minutes. The selected configurations are saved in the `tuned_results` and `ordinal_results` folders.

Search ranges and sizes were:

- Lasso alpha: 0.0002, 0.0003, 0.0005, 0.0008, 0.001 (all five tested).
- ElasticNet alpha: 0.0002, 0.0003, 0.0005, 0.0008; `l1_ratio`: 0.70, 0.85, 0.95 (all 12 combinations tested).
- SVR: `C` 10/20/40/60; epsilon 0.005/0.008/0.01/0.015; gamma 0.0001/0.0002/0.0003/0.0005/`scale`; 8 random configurations tested.
- Gradient Boosting: estimators 1,000/1,800/2,600; learning rate 0.02/0.03/0.05; depth 2/3/4; minimum leaf size 5/10/15; max-features `sqrt`/0.6/0.8; loss Huber/squared error; 6 random configurations tested.
- XGBoost: estimators 700/1,100/1,600; learning rate 0.02/0.03/0.05; depth 2/3/4; minimum child weight 1/2/4; subsample 0.6/0.75/0.9; column sample 0.5/0.7/0.9; L1 regularization 0/0.1/0.5; L2 regularization 0.5/1/2/5; 6 random configurations tested.
- LightGBM: estimators 500/800/1,100; learning rate 0.02/0.03/0.05; leaves 5/7/10/15; depth -1/3/4/5; minimum child samples 5/10/15/20; feature fraction 0.5/0.7/0.9; bagging fraction 0.7/0.8/0.9; bagging frequency 1/5; L2 regularization 0.1/1/5; 6 random configurations tested.

The selected parameter examples were:

| Model | Tuned configuration |
| --- | --- |
| Lasso | `alpha=0.0005` |
| ElasticNet | `alpha=0.0008`, `l1_ratio=0.70` |
| SVR | `C=20`, `epsilon=0.008`, `gamma=0.0005` |
| Gradient Boosting | 1,000 estimators, learning rate 0.05, depth 4, 15 minimum leaf samples, square-error loss |
| XGBoost | 700 estimators, learning rate 0.05, depth 3, `subsample=0.75`, `colsample_bytree=0.70`, `reg_lambda=2` |
| LightGBM | 1,100 estimators, learning rate 0.02, 5 leaves, depth 3, `feature_fraction=0.5`, `bagging_fraction=0.7`, `reg_lambda=5` |

The final outlier-retaining diagnostic selected slightly different values for some models. Those values and the full search spaces are recorded in the corresponding JSON files and Python scripts.

## Experiment chronology and outcomes

| Experiment | Local result | Kaggle result | Outcome |
| --- | ---: | ---: | --- |
| Original course-style pipeline: 5-fold shuffled CV, 7-model nonnegative blend | Printed blend RMSE **0.1069** | Not recorded for that exact file | The blend weights were fit and scored on the same OOF predictions, so 0.1069 was optimistic. Individual OOF scores ranged from about 0.1117 for Lasso to 0.1171 for Kernel Ridge. |
| Fresh pipeline with a 20% holdout, ElasticNet grid search, and 6–7 models | Holdout blend RMSE **0.11340** | **0.12176**, about 22.1% | Best general submission. |
| Parameter-tuned version: grid search for Lasso/ElasticNet; randomized search for SVR, Gradient Boosting, XGBoost, LightGBM | Holdout blend RMSE **0.11045** | **0.12269** | Local validation improved, Kaggle score worsened. The local split did not predict the public test result. |
| 75/25 log-space blend of the fresh and tuned submissions | Full-data OOF blend RMSE about **0.10718** | **0.12183** | Slight OOF gain did not translate to Kaggle. |
| Ordinal-category version with fresh searches | Holdout blend RMSE **0.10845** | **0.12262** | Better local holdout score, worse Kaggle score. |
| Global model retaining all training rows | Holdout blend RMSE **0.12572** | Not submitted | Poor overall validation, but it produced a much lower estimate for a rare test profile. |
| Targeted partial-sale adjustment for Id 2550 | Not independently validated against a known label | **0.11963**, about 12% | Successful final submission. Only Id 2550 changed. |

The tuned-script search CV scores and the post-search OOF diagnostics should not be presented as unbiased final estimates. Hyperparameters were selected using development data, then development OOF predictions were reused to estimate blend weights. The 20% holdout was more independent, but it was consulted repeatedly while developing models and features. Kaggle’s public score was the decisive evaluation.

## What failed and what we learned

### Broad parameter tuning

The tuned blend looked better locally (0.11045 versus 0.11340) but scored worse on Kaggle (0.12269 versus 0.12176). Wider or more aggressive searches were therefore not automatically useful. The searches were selecting for a small local split that did not represent the Kaggle public subset closely enough.

### More scaling

Numeric features already passed through `RobustScaler` for the linear models and SVR. Tree models are largely insensitive to scaling. Standardizing everything was unlikely to solve the observed leaderboard gap.

### Ordinal encodings

Encoding naturally ordered categories improved the local holdout result to 0.10845. The Kaggle result was 0.12262, so this change alone was not a reliable leaderboard improvement.

### Keeping all outliers globally

Two training rows were unusually large, inexpensive, new partial-sale houses:

- Id 524: 4,676 square feet, overall quality 10, Edwards, built 2007, partial sale, SalePrice $184,750.
- Id 1299: 5,642 square feet, overall quality 10, Edwards, built 2008, partial sale, SalePrice $160,000.

The global outlier-retaining blend had a holdout RMSE of 0.12572, so it was not a good general model. It did, however, make the model attend to these rare cases.

### CatBoost, tree ensembles, and calibration

A direct CatBoost test used 2,500 iterations, depth 5, learning rate 0.03, L2 leaf regularization 4, and 200-round early stopping across 5 folds. It scored OOF RMSE 0.11520, with selected fold iterations 1,932, 1,839, 2,244, 2,441, and 1,073, so it was not added to the submission blend. ExtraTrees scored 0.13495 and RandomForest 0.13600 on the held-out split, so both were dropped. An OOF log-price calibration slightly improved the in-sample OOF metric (0.10742 to 0.10717) but became worse under cross-fitting (0.10749), so no calibration was used.

A train-versus-test adversarial classifier had AUC about 0.51, indicating no broad feature-distribution shift. A small number of unusual cases were a more plausible issue than a general train/test mismatch.

K-nearest-neighbor spot checks for Id 2550, using the scaled one-hot feature space, predicted roughly $195,000–$272,000 depending on neighbor count. Its nearest neighbors were not the two unusual Edwards houses, so this method was not used for the final adjustment.

## The successful targeted adjustment

Test Id 2550 had the same rare profile as the two unusual training rows:

- `GrLivArea` above 4,500 square feet
- `OverallQual` at least 10
- Edwards neighborhood
- New sale type and Partial sale condition
- Built in 2007 or later

The general model, trained without the two unusual houses, predicted about **$802,686** for Id 2550. The outlier-retaining model predicted about **$457,921**. Rather than replacing the whole submission, the final candidate used the midpoint on the log-price scale for matching test rows:

`exp(0.5 * log(1 + best_prediction) + 0.5 * log(1 + outlier_prediction)) - 1`

That gave Id 2550 a final prediction of about **$606,273**. No other test prediction changed. The resulting Kaggle score was **0.11963**, and the reported rank improved to approximately the 12th percentile.

This is the main finding: the useful gain came from recognizing a rare, test-visible profile that closely matched unusual labeled training examples. A global change performed poorly; a narrowly applied adjustment improved the actual Kaggle score.

## Reproducibility files

- `houseprices_fresh.py`: baseline pipeline and visuals.
- `houseprices_tuned.py`: bounded parameter searches.
- `houseprices_ordinal.py`: tuned version with ordered category ranks.
- `houseprices_keep_outliers.py`: diagnostic model retaining all labeled rows; not the recommended general model.
- `make_partial_case_candidate.py`: creates the successful targeted candidate.
- `submission_fresh.csv`: prior best submission, Kaggle score 0.12176.
- `submission_tuned.csv`: Kaggle score 0.12269.
- `submission_blend_75_25.csv`: Kaggle score 0.12183.
- `submission_ordinal.csv`: Kaggle score 0.12262.
- `submission_partial_case.csv`: final best submission, Kaggle score 0.11963.
- `fresh_results/`, `tuned_results/`, `ordinal_results/`, `keep_outlier_results/`: saved metrics and presentation figures.

## Saved visuals

![Tuned model comparison](tuned_results/01_tuned_scores.png)

![Ordinal-feature model comparison](ordinal_results/01_ordinal_scores.png)

![Final local holdout prediction scatter](ordinal_results/02_holdout_predictions.png)

## Suggested presentation outline

1. Explain the log-price RMSE metric and why the target was log-transformed.
2. Show the leakage-safe preprocessing and engineered area/quality features.
3. Compare model families and describe the bounded grid/randomized searches.
4. Show the mismatch between local validation and Kaggle scores; explain why one holdout and OOF blend scores can mislead.
5. Introduce the rare Id 2550 profile and its close matches in training.
6. Show the one-row log-space adjustment and the score change from 0.12176 to 0.11963.
7. State the limitation clearly: the final gain is targeted to a rare pattern and is not evidence that the outlier-retaining model is best for all houses.
