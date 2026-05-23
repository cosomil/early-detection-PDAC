from pathlib import Path
import pandas as pd
import joblib

from set_constants import PARAMS


def get_input_csv() -> Path:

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


def get_model_pickle() -> Path:

    while True:
        model_path = input("Enter the path to the trained model pickle file: ").strip()

        if not model_path:
            print("No path was entered. Please try again.")
            continue

        path = Path(model_path)

        if not path.exists():
            print(f"File does not exist: {path}")
            continue

        if path.suffix.lower() not in [".pkl", ".pickle", ".joblib"]:
            print("Please specify a pickle/joblib file.")
            continue

        return path.resolve()


def load_model(model_path: Path):
    model_package = joblib.load(model_path)

    if isinstance(model_package, dict):
        model = model_package["model"]
        features = model_package.get("features", PARAMS)
    else:
        model = model_package
        features = PARAMS

    return model, features


def main():
    input_csv_path = get_input_csv()
    model_path = get_model_pickle()

    df = pd.read_csv(input_csv_path)

    model, features = load_model(model_path)

    df_X = df[features]

    y_score = model.predict_proba(df_X)[:, 1]

    print(f"Prediction score: {y_score}")


if __name__ == "__main__":
    main()
