import os
from pathlib import Path
import pandas as pd

import gaussian_fitting as gf
from output import result
from scatter_fitting import paramater_calculator, scatter_fitting, scatter_image_output


def get_input_csv() -> (
    Path
):  # ""が付いていても大丈夫にするために、strip()を使用して前後の空白を削除するように変更

    while True:
        csv_path = input("Enter the path to the CSV file to analyze: ").strip()
        csv_path = csv_path.strip('"').strip("'")  # 前後の " または ' を除去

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


def get_sample_csv() -> Path:  # 論文掲載時は削除

    while True:
        csv_path = input("Enter the path to the sample CSV file: ").strip()
        csv_path = csv_path.strip('"').strip("'")  # 前後の " または ' を除去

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


def main():
    input_csv_path = get_input_csv()
    sample_csv_path = get_sample_csv()  # 論文掲載時は削除
    os.chdir(input_csv_path.parent)
    df_all = pd.read_csv(input_csv_path)
    data_list = df_all["Filename"].unique()
    analysis_result_all = pd.DataFrame()
    df_sample = pd.read_csv(sample_csv_path)  # 論文掲載時は削除

    for i in data_list:
        df = df_all[df_all["Filename"] == i]
        # _000_と.nd2の間の部分を抽出
        data_name = i.split("_000_")[1].split(".nd2")[0]
        try:
            sample_name = df_sample[df_sample.data == data_name].iloc[0, 1]
        except IndexError:
            print(f"No sample name found for {data_name}")
            continue
        print(f"Processing {data_name} with sample name: {sample_name}")

        # sample_nameがQCのときとblankの時はスキップする
        if sample_name in ["QC", "blank"]:
            continue

        green, red, all_well, df_new = gf.data_construction(df)

        try:
            g2, g3, g4, g5, r1, r2, r3, r4, r5 = scatter_fitting(green, red)
            scatter_image_output(
                green, red, g2, g3, g4, g5, r1, r2, r3, r4, r5, data_name
            )
            (
                dpp4_homodimer,
                dpp4_fap_heterodimer,
                fap_homodimer,
                dpp4_homodimer_ratio,
            ) = paramater_calculator(green, red, g3, g4, g5, r1, r3, r5, all_well)
        except Exception as e:
            print(f"Error processing {data_name}: {e}")
            continue

        analysis_result = result(
            data_name=data_name,
            total_wells=all_well,
            dpp4_homodimer=dpp4_homodimer,
            dpp4_fap_heterodimer=dpp4_fap_heterodimer,
            fap_homodimer=fap_homodimer,
            dpp4_homodimer_ratio=dpp4_homodimer_ratio,
            total_lambda=len(df_new) / all_well,
        )
        analysis_result_all = pd.concat(
            [analysis_result_all, analysis_result.to_frame().T], ignore_index=True
        )
        print(f"Finished processing {data_name}")

    analysis_result_all.to_csv(f"{data_name}_result.csv")


if __name__ == "__main__":
    main()
