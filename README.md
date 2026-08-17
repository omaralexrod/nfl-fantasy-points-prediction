## NFL-Fantasy-Points-Prediction

Predicting next-game fantasy points for NFL skill position players using rolling performance trends.

## Overview

Fantasy football managers make weekly start/sit decisions based on gut feel and recent form, but how predictable is a player's next game actually? This project builds and compares several models to predict fantasy points (PPR scoring) for QBs, RBs, and WRs based on their recent performance trends, then tests whether the models can beat a simple "recent average" baseline.

The resulting analysis can help:

- **Fantasy football players** understand how much recent performance actually predicts next-game output
- **Analysts** compare simple statistical models against more complex ones for a real sports prediction task
- **Anyone curious about sports analytics** see where predictive modeling adds value over intuition, and where it doesn't

## Data

Weekly player-game stats for the 2018-2023 NFL seasons, pulled via the `nfl_data_py` package (which sources from `nflfastR`). Filtered to the three primary skill positions: QB, RB, and WR (25,441 player-games after filtering).

No local file download needed. Data is pulled directly in the notebook via:
```python
import nfl_data_py as nfl
weekly = nfl.import_weekly_data(seasons)
```

## Approach

1. **Filtering and cleaning** - filtered to QB/RB/WR positions, selected relevant columns, and filled missing efficiency stats (EPA) with 0 where a player had no relevant plays that week.
2. **Feature engineering** - built 3-game and 5-game rolling averages (shifted to only use prior games, avoiding data leakage) for fantasy points and key stat categories, since recent form is the core predictive signal being tested.
3. **Train/test split** - trained on 2018-2022 seasons, held out all of 2023 as the test set, preserving chronological order rather than a random split.
4. **Modeling** - compared a simple baseline (3-game average), Linear Regression, Ridge, Lasso, and Random Forest.
5. **Validation** - ran 5-fold time series cross-validation to check that results were stable rather than a lucky train/test split, and trained separate position-specific models to see if specialization helped.

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (3-game avg) | 7.185 | 5.296 | 0.234 |
| **Linear Regression** | **6.688** | **5.034** | **0.336** |
| Ridge (α=1) | 6.688 | 5.034 | 0.336 |
| Lasso (α=0.1) | 6.711 | 5.113 | 0.331 |
| Random Forest | 6.905 | 5.300 | 0.292 |

Linear Regression was the best-performing model on the held-out 2023 season, modestly but consistently beating the naive 3-game-average baseline. Notably, the simpler linear models outperformed Random Forest here, suggesting the relationship between recent form and next-game output is close to linear rather than highly non-linear. Position-specific models (RMSE: QB 7.801, RB 6.636, WR 6.837) did not meaningfully outperform the combined model, and 5-fold time series cross-validation confirmed the ranking was stable rather than a fluke of the 2023 test split. Overall, recent performance is a real but limited predictor - useful as one input among several, not a reliable standalone forecast.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (Linear Regression, Ridge, Lasso, Random Forest, TimeSeriesSplit)
- nfl_data_py
- matplotlib, seaborn

## Future Improvements

- Add matchup-strength features (opponent defense rankings, pace of play)
- Incorporate injury status and snap count trends
- Test gradient boosting (XGBoost/LightGBM) against the current model set
- Build a rolling weekly retraining pipeline to simulate real in-season use

## Author

Omar Rodriguez Arellano

Part of my [Data Science Portfolio](https://omaralexrod.github.io)
