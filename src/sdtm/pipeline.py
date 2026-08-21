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



def main():

    trial = simulate_final_trial()

    patients = trial.patients

    print("Generating DM...")

    generate_dm(patients)

    print("Generating LB...")

    generate_lb(patients)

    print("Generating EX...")

    generate_ex(patients)

    print("Generating DS...")

    generate_ds(patients)

    print("Generating AE...")

    generate_ae(patients)

    print("Generating MH...")

    generate_mh(patients)

    print("Generating VS...")
    generate_vs(patients)

    print("Generating EG...")
    generate_eg(patients)

  
    print("Generating RS...")
    generate_rs(patients)

    print("SDTM generation complete.")

if __name__ == "__main__":

    main()



