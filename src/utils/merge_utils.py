import pandas as pd


def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on="USUBJID",
    how="left",
    validate="one_to_one"
) -> pd.DataFrame:
    """
    Safely merge two DataFrames while ensuring the row count
    of the left DataFrame is preserved.
    """

    before = len(left)

    merged = left.merge(
        right,
        on=on,
        how=how,
        validate=validate
    )

    after = len(merged)

    if before != after:
        raise ValueError(
            f"Merge changed row count ({before} -> {after})"
        )

    return merged



