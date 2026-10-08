import pandas as pd


def _require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def _unique(df, columns, name):
    if df.duplicated(columns).any():
        raise ValueError(
            f"{name}: duplicate key {columns}"
        )


def _valid_dates(df, columns, name):
    for col in columns:
        if col in df.columns:
            parsed = pd.to_datetime(
                df[col],
                errors="coerce"
            )

            bad = df[col].notna() & parsed.isna()

            if bad.any():
                raise ValueError(
                    f"{name}: invalid dates in {col}"
                )


def validate_sdtm_package(
    dm,
    lb,
    ae,
    ex,
    ds,
    eg,
    rs,
    vs,
    mh,
):
    print("\n========== SDTM PACKAGE VALIDATION ==========")

    datasets = {
        "DM": dm,
        "LB": lb,
        "AE": ae,
        "EX": ex,
        "DS": ds,
        "EG": eg,
        "RS": rs,
        "VS": vs,
        "MH": mh,
    }

    # --------------------------------
    # IDs + DOMAIN
    # --------------------------------
    dm_ids = set(dm["USUBJID"])

    for domain, df in datasets.items():

        _require(
            df,
            ["STUDYID", "DOMAIN", "USUBJID"],
            domain,
        )

        if df["USUBJID"].isna().any():
            raise ValueError(
                f"{domain}: missing USUBJID"
            )

        if not (df["DOMAIN"] == domain).all():
            raise ValueError(
                f"{domain}: invalid DOMAIN value"
            )

        if not set(df["USUBJID"]).issubset(dm_ids):
            raise ValueError(
                f"{domain}: subject not present in DM"
            )

    # --------------------------------
    # Keys
    # --------------------------------
    _unique(dm, ["USUBJID"], "DM")
    _unique(lb, ["USUBJID", "LBSEQ"], "LB")
    _unique(ae, ["USUBJID", "AESEQ"], "AE")
    _unique(ex, ["USUBJID", "EXSEQ"], "EX")
    _unique(ds, ["USUBJID", "DSSEQ"], "DS")
    _unique(eg, ["USUBJID", "EGSEQ"], "EG")
    _unique(rs, ["USUBJID", "RSSEQ"], "RS")
    _unique(vs, ["USUBJID", "VSSEQ"], "VS")
    _unique(mh, ["USUBJID", "MHSEQ"], "MH")

    # --------------------------------
    # Dates
    # --------------------------------
    _valid_dates(dm, ["RFSTDTC", "RFENDTC"], "DM")
    _valid_dates(lb, ["LBDTC"], "LB")
    _valid_dates(ae, ["AESTDTC"], "AE")
    _valid_dates(ex, ["EXSTDTC"], "EX")
    _valid_dates(ds, ["DSSTDTC"], "DS")
    _valid_dates(eg, ["EGDTC"], "EG")
    _valid_dates(rs, ["RSDTC"], "RS")
    _valid_dates(vs, ["VSDTC"], "VS")

    # --------------------------------
    # Basic domain logic
    # --------------------------------
    if not ae["AETOXGR"].between(1, 5).all():
        raise ValueError("AE: invalid CTCAE grade")

    if not ae["AESEV"].isin(
        ["MILD", "MODERATE", "SEVERE"]
    ).all():
        raise ValueError("AE: invalid severity")

    if (ex["EXDOSE"] <= 0).any():
        raise ValueError(
            "EX: non-positive administered dose"
        )

    if not eg["EGSTRESN"].between(0, 100).all():
        raise ValueError(
            "EG: invalid LVEF value"
        )

    if not rs["RSORRES"].isin(
        ["CR", "PR", "SD", "PD", "NE"]
    ).all():
        raise ValueError(
            "RS: invalid RECIST response"
        )

    if (lb["LBSTRESN"] < 0).any():
        raise ValueError(
            "LB: negative laboratory value"
        )

    print("✓ SDTM package validation passed")
