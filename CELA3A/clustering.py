import numpy as np
import matplotlib.pyplot as plt
from output import THRESHOLD


def cela3a_filtering(df_new, df_filter):
    # ここからフィルタリングの操作
    # 新しい列を初期化
    df_new["6 spots_average"] = None
    df_new["6 spots_count"] = 0

    for mpi in range(1, 13):
        df_new_field = df_new[df_new["MultiPointIndex"] == mpi]
        df_filter_field = df_filter[df_filter["MultiPointIndex"] == mpi]

        for idx, row in df_new_field.iterrows():
            cx, cy = row["CenterX"], row["CenterY"]

            # CenterX/Y ±範囲でマッチ（MultiPointIndexはすでに限定済み）
            matched_aux = df_filter_field[
                (df_filter_field["Center2X"].between(cx - 8, cx + 8))
                & (df_filter_field["Center2Y"].between(cy - 10, cy + 10))
            ]

            count_matched = len(matched_aux)

            if count_matched > 0:
                avg_mCherry = matched_aux["_6_spots_mean"].mean()
                df_new.at[idx, "6 spots_average"] = avg_mCherry
                df_new.at[idx, "6 spots_count"] = count_matched

    df_cela3a = df_new[(df_new["mCherry_mean"] - df_new["6 spots_average"]) < 300]
    green_cela3a = (
        df_cela3a.FITC_Sum - (df_cela3a.FITC_Max + df_cela3a.FITC_Min)
    ).to_numpy()
    red_cela3a = (
        df_cela3a.mCherry_Sum - (df_cela3a.mCherry_Max + df_cela3a.mCherry_Min)
    ).to_numpy()

    return green_cela3a, red_cela3a


def scatter_image_output(green, red, green_cela3a, red_cela3a, data_name):
    fig, ax = plt.subplots(figsize=(8.7, 8))
    ax.scatter(green, red, color="black", s=3)
    ax.scatter(green_cela3a, red_cela3a, color="red", s=3.5)
    ax.vlines(THRESHOLD, 0, 50000, colors="red", linestyles="dashed", linewidth=3)
    ax.set_xlabel("Green fluorescence intensity (a.u.)", fontsize=24)
    ax.set_ylabel("Red fluorescence intensity (a.u.)", fontsize=24)
    ax.set_xlim(0, 50000)
    ax.set_ylim(0, 50000)
    ax.tick_params(labelsize=24)

    fig.tight_layout()
    fig.savefig(f"{data_name}_scatter.png", dpi=300)
    plt.close(fig)


def calculate_cela3a(green_cela3a, total_wells):
    cela3a = np.size(green_cela3a[green_cela3a > THRESHOLD]) / total_wells

    return cela3a
