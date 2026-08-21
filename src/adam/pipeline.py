import pandas as pd

from src.utils.config import SDTM_DATA,ADAM_DATA

from src.adam.adsl import generate_adsl
from src.adam.adlb import generate_adlb
from src.adam.adae import generate_adae
from src.adam.adex import generate_adex
from src.adam.adeg import create_adeg,save_adeg
from src.adam.validators.adeg_validator import validate_adeg
from src.adam.validators.adam_validator import validate_adam



def run_adam_pipeline():

    print("Loading SDTM datasets...")

    dm = pd.read_csv(SDTM_DATA / "dm.csv")
    mh = pd.read_csv(SDTM_DATA / "mh.csv")
    vs = pd.read_csv(SDTM_DATA / "vs.csv")
    lb = pd.read_csv(SDTM_DATA / "lb.csv")
    eg = pd.read_csv(SDTM_DATA / "eg.csv")
    ex = pd.read_csv(SDTM_DATA / "ex.csv")
    ds = pd.read_csv(SDTM_DATA / "ds.csv")
    ae = pd.read_csv(SDTM_DATA / "ae.csv")
   
    print("Building ADSL...")

    adsl = generate_adsl(
        dm=dm,
        mh=mh,
        vs=vs,
        lb=lb,
        eg=eg,
        ex=ex,
        ds=ds
        
    )

    print("Building ADLB...")

    adlb = generate_adlb(
        lb=lb,
        adsl=adsl
    )

    print("Building ADAE...")

    adae = generate_adae(
        ae=ae,
        adsl=adsl
    )

    print("Building ADEX...")

    adex = generate_adex(
        ex=ex,
        adsl=adsl
    )
    print("Building ADEG...")

    adeg = create_adeg(
        eg,
        adsl
    )
    validate_adeg(adeg)
    save_adeg(adeg)



    print("ADaM pipeline completed.")

    return {
        "ADSL": adsl,
        "ADLB": adlb,
        "ADAE": adae,
        "ADEX": adex,
        "ADEG" : adeg,

    }







if __name__ == "__main__":

    dataset = run_adam_pipeline()
    
    validate_adam(
            dataset["ADSL"],
            dataset["ADLB"],
            dataset["ADAE"],
            dataset["ADEX"],
            dataset["ADEG"]
            
        )
    print("\n========== ADaM SUMMARY ==========")

    print(f"ADSL : {len(dataset["ADSL"]):,}")
    print(f"ADLB : {len(dataset["ADLB"]):,}")
    print(f"ADAE : {len(dataset["ADAE"]):,}")
    print(f"ADEX : {len(dataset["ADEX"]):,}")
    print(f"ADEG : {len(dataset["ADEG"]):,}")

    print(f"\nPatients : {(dataset["ADSL"]).USUBJID.nunique():,}")

    print("===============================\n")

