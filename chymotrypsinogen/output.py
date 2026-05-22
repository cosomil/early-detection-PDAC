import pandas as pd
import pathlib

BASE_DIR = pathlib.Path(__file__).resolve().parent
MASTER_PICKLE_BASENAME = BASE_DIR / "master_green_red.pkl"


def result(
    data_name: str,
    total_wells: int,
    ctrb1: float | None,
    ctrb2: float | None,
    ctrb1_per_ctrb2: float | None,
    total_lambda: float | None,
) -> pd.Series:
    return pd.Series(
        {
            "data_name": data_name,
            "total_wells": total_wells,
            "CTRB1": ctrb1,
            "CTRB2": ctrb2,
            "CTRB1/CTRB2": ctrb1_per_ctrb2,
            "total_lambda": total_lambda,
        }
    )
