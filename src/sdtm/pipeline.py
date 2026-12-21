from pathlib import Path
from SIMULATED_DATASET.trial import simulate_final_trial
from src.sdtm.dm import generate_dm
from src.sdtm.lb import generate_lb
from src.sdtm.ex import generate_ex
from src.sdtm.ds import generate_ds
from src.sdtm.ae import generate_ae
from src.sdtm.mh import generate_mh
from src.sdtm.vs import generate_vs
from src.sdtm.eg import generate_eg
from src.sdtm.rs import generate_rs
from src.sdtm.validators.sdtm_validator import validate_sdtm_package



def main():

    trial = simulate_final_trial()

    patients = trial.patients

    print("Generating DM...")

    dm = generate_dm(patients)

    print("Generating LB...")

    lb = generate_lb(patients)

    print("Generating EX...")

    ex = generate_ex(patients)

    print("Generating DS...")

    ds = generate_ds(patients)

    print("Generating AE...")

    ae = generate_ae(patients)

    print("Generating MH...")

    mh = generate_mh(patients)

    print("Generating VS...")
    vs = generate_vs(patients)

    print("Generating EG...")
    eg = generate_eg(patients)

  
    print("Generating RS...")
    rs = generate_rs(patients)

    validate_sdtm_package(dm=dm,
                          lb=lb,
                          ae=ae,
                          ex=ex,
                          ds=ds,
                          eg=eg,
                          rs=rs,
                          vs=vs,
                          mh=mh,)



    print("SDTM generation complete.")

if __name__ == "__main__":

    main()



