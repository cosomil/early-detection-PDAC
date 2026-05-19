import matplotlib

matplotlib.use("Agg")
import numpy as np
import gaussian_fitting as gf

from matplotlib import rcParams
import matplotlib.pyplot as plt

plt.ioff()


def scatter_fitting(green, red) -> tuple:

    _, _, r1 = gf.FAP_R(red)
    _, _, _, _, g2, g3, g4, g5, _ = gf.DPP4_G(green[r1 < red])
    _, _, _, _, r2, r3, r4, r5, _, _, _ = gf.DPP4_R(
        red[r1 < red], red, green[r1 < red], green, g2, g3, g4, g5
    )

    return (g2, g3, g4, g5, r1, r2, r3, r4, r5)


def scatter_image_output(green, red, g2, g3, g4, g5, r1, r2, r3, r4, r5, data_name):
    rcParams["font.family"] = "Arial"
    plt.rcParams["axes.linewidth"] = 2.0

    fig, ax = plt.subplots(figsize=(8.7, 8))

    ax.vlines(g2, r1, r5, colors="red", linestyles="dashed", linewidth=3)
    ax.vlines(g3, r1, r5, colors="red", linestyles="dashed", linewidth=3)
    ax.vlines(g4, r1, r3, colors="red", linestyles="dashed", linewidth=3)
    ax.vlines(g5, r1, r3, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r1, 0, 25000, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r2, g2, g3, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r2, g4, g5, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r3, g4, g5, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r4, g2, g3, colors="red", linestyles="dashed", linewidth=3)
    ax.hlines(r5, g2, g3, colors="red", linestyles="dashed", linewidth=3)

    ax.scatter(green, red, color="black", s=3, alpha=1)

    ax.set_xlabel("Green fluorescence intensity (a.u.)", fontsize=24)
    ax.set_ylabel("Red fluorescence intensity (a.u.)", fontsize=24)
    ax.set_xlim([0, 25000])
    ax.set_ylim([0, 100000])
    ax.set_title(f"{data_name}_scatter", fontsize=16)
    ax.tick_params(labelsize=24)

    fig.tight_layout()
    fig.savefig(f"{data_name}_scatter.png", dpi=300)
    plt.close(fig)


def paramater_calculator(green, red, g3, g4, g5, r1, r3, r5, total_wells) -> tuple:

    area_1 = (green < g3) & (r1 < red) & (red < r5)
    area_2 = (g4 < green) & (green < g5) & (r1 < red) & (red < r3)
    area_3 = red < r1

    dpp4_homodimer = np.size(green[area_1]) / total_wells
    dpp4_fap_heterodimer = np.size(green[area_2]) / total_wells
    fap_homodimer = np.size(green[area_3]) / total_wells

    if dpp4_homodimer + dpp4_fap_heterodimer == 0:
        dpp4_homodimer_ratio = 0
    else:
        dpp4_homodimer_ratio = (dpp4_homodimer) / (
            dpp4_homodimer + dpp4_fap_heterodimer
        )

    return dpp4_homodimer, dpp4_fap_heterodimer, fap_homodimer, dpp4_homodimer_ratio
