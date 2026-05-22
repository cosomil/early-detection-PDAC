import pandas as pd

THRESHOLD = 12578


def result(
    data_name: str,
    total_wells: int,
    cela3a: float | None,
    total_lambda: float | None,
) -> pd.Series:
    return pd.Series(
        {
            "data_name": data_name,
            "total_wells": total_wells,
            "CELA3A": cela3a,
            "total_lambda": total_lambda,
        }
    )
