import pandas as pd


def result(
    data_name: str,
    total_wells: int,
    dpp4_homodimer: float | None,
    dpp4_fap_heterodimer: float | None,
    fap_homodimer: float | None,
    dpp4_homodimer_ratio: float | None,
    total_lambda: float | None,
) -> pd.Series:
    return pd.Series(
        {
            "data_name": data_name,
            "all_well": total_wells,
            "DPP4_homodimer": dpp4_homodimer,
            "DPP4_FAP_heterodimer": dpp4_fap_heterodimer,
            "FAP_homodimer": fap_homodimer,
            "DPP4/FAP": dpp4_homodimer_ratio,
            "total_lambda": total_lambda,
        }
    )
