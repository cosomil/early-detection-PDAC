import os
from pathlib import Path
import pandas as pd
import numpy as np

from clustering import (
    cela3a_filtering,
    scatter_image_output,
    calculate_cela3a,
)

from output import result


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

        filter_csv_path = input("Enter the path to the filter CSV file: ").strip()

        if not filter_csv_path:
            print("No path was entered. Please try again.")
            continue

        filter_path = Path(filter_csv_path)

        if not filter_path.exists():
            print(f"File does not exist: {filter_path}")
            continue

        if filter_path.suffix.lower() != ".csv":
            print("Please specify a CSV file.")
            continue

        return path.resolve(), filter_path.resolve()


def data_construction(df):
    cols_df = df.columns.tolist()
    df_new = pd.DataFrame(index=[], columns=cols_df)
    all_well = np.empty(0)

    for j in range(1, 13):
        df_s = df[df.MultiPointIndex == j]

        if len(df_s) == 0:
            continue

        wells = df_s.All_well_count.unique()[0]

        if wells > 5000:
            df_new = pd.concat([df_new, df_s])
            all_well = np.append(all_well, wells)

    all_well = np.sum(all_well)

    green = df_new.FITC_Sum - (df_new.FITC_Max + df_new.FITC_Min)
    red = df_new.mCherry_Sum - (df_new.mCherry_Max + df_new.mCherry_Min)

    return green, red, all_well, df_new


def main():
    input_csv_path, filter_csv_path = get_input_csv()
    df = pd.read_csv(input_csv_path)
    df_filter = pd.read_csv(filter_csv_path)
    data_name = input_csv_path.stem
    os.chdir(input_csv_path.parent)

    green, red, all_well, df_new = data_construction(df)
    green_cela3a, red_cela3a = cela3a_filtering(df_new, df_filter)
    scatter_image_output(green, red, green_cela3a, red_cela3a, data_name)
    cela3a = calculate_cela3a(green_cela3a, all_well)

    analysis_result = result(
        data_name=data_name,
        total_wells=all_well,
        cela3a=cela3a,
        total_lambda=len(df_new) / all_well,
    )
    analysis_result.to_csv(f"{data_name}_result.csv")


if __name__ == "__main__":
    main()
