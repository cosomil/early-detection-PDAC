import os
from pathlib import Path
import pandas as pd
import numpy as np

from clustering import clustering_assign, scatter_image_output, paramater_calculator
from output import result, MASTER_PICKLE_BASENAME

BASE_DIR = Path(__file__).resolve().parent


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

    return all_well, df_new


def main():
    input_csv_path = get_input_csv()
    df = pd.read_csv(input_csv_path)
    df_master = pd.read_pickle(MASTER_PICKLE_BASENAME)
    data_name = input_csv_path.stem
    os.chdir(input_csv_path.parent)

    all_well, df_new = data_construction(df)
    df_labeled_sample = clustering_assign(df_new, df_master)
    scatter_image_output(df_labeled_sample, data_name)
    ctrb1, ctrb2, ctrb1_per_ctrb2 = paramater_calculator(df_labeled_sample, all_well)

    analysis_result = result(
        data_name=data_name,
        total_wells=all_well,
        ctrb1=ctrb1,
        ctrb2=ctrb2,
        ctrb1_per_ctrb2=ctrb1_per_ctrb2,
        total_lambda=len(df_new) / all_well,
    )
    analysis_result.to_csv(f"{data_name}_result.csv")


if __name__ == "__main__":
    main()
