import joblib
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold

from set_constants import (
    PARAMS,
    HYPERPARAMETER_GRID,
    SEED,
    N_SPLITS,
    N_REPEATS,
    METRICS,
    LABEL_COL,
)


def get_train_csv() -> Path:

    while True:
        csv_path = input("Enter the path to the CSV file to analyze: ").strip()

        if not csv_path:
            print("No path was entered. Please try again.")
            continue

        path = Path(csv_path)

        if not path.exists():
            print(f"File does not exist: {path}")
            continue

        if path.suffix.lower() != ".csv":
            print("Please specify a CSV file.")
            continue

        return path.resolve()


def hyperparameter_exploration(
    X: pd.DataFrame, y: pd.Series, params: dict, metric: str
) -> dict:

    model = RandomForestClassifier(random_state=SEED)

    rf_param_grid = params
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )

    grid_search = GridSearchCV(
        estimator=model, param_grid=rf_param_grid, scoring=metric, cv=cv
    )
    grid_search.fit(X, y)

    return grid_search.best_params_


def save_model(
    model: RandomForestClassifier,
    output_path: Path,
    best_params: dict,
) -> None:
    model_package = {
        "model": model,
        "best_params": best_params,
        "features": PARAMS,
        "label_col": LABEL_COL,
        "positive_label": "PC",
        "negative_label": "non-PC",
        "seed": SEED,
        "metric": METRICS,
    }

    joblib.dump(model_package, output_path)


def load_model(model_path: Path) -> dict:
    model_package = joblib.load(model_path)
    return model_package


def main():
    input_csv_path = get_train_csv()
    df_train = pd.read_csv(input_csv_path)
    train_X = df_train[PARAMS]
    train_y = df_train[LABEL_COL].apply(lambda x: 1 if x == "PC" else 0)

    best_params = hyperparameter_exploration(
        X=train_X, y=train_y, params=HYPERPARAMETER_GRID, metric=METRICS
    )

    model = RandomForestClassifier(random_state=SEED, **best_params)
    model.fit(train_X, train_y)

    output_path_str = input(
        "Enter the path to save the trained model (e.g., model.pkl): "
    ).strip()

    output_path = Path(output_path_str)

    save_model(
        model=model,
        output_path=output_path,
        best_params=best_params,
    )


if __name__ == "__main__":
    main()
