import pandas as pd

df = pd.read_csv("data/ml/features_dataset.csv")

target = "NEXT_PLT_G3"

corr = (
    df.corr(numeric_only=True)[target]
      .sort_values(ascending=False)
)

print(corr.head(25))

target = "NEXT_ANC_G3"

corr = (
    df.corr(numeric_only=True)[target]
      .sort_values(ascending=False)
)

print(corr.head(25))

target = "NEXT_LIVER_G3"

corr = (
    df.corr(numeric_only=True)[target]
      .sort_values(ascending=False)
)

print(corr.head(25))


target = "NEXT_ANY_G3"

corr = (
    df.corr(numeric_only=True)[target]
      .sort_values(ascending=False)
)

print(corr.head(25))




import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/ml/features_dataset.csv")

pairs = [
    ("NEXT_ANC_G3","PREV_ANC_G3"),
    ("NEXT_PLT_G3","PREV_PLT_G3"),
    ("NEXT_LIVER_G3","PREV_LIVER_G3"),
    ("NEXT_ANY_G3","PREV_ANY_G3"),
]

for target,feature in pairs:

    auc = roc_auc_score(
        df[target],
        df[feature]
    )

    print()
    print(target)
    print(feature)
    print("Single-feature ROC AUC:",round(auc,3))
import pandas as pd

df = pd.read_csv("data/ml/features_dataset.csv")

pairs = [
    ("NEXT_ANC_G3","PREV_ANC_G3"),
    ("NEXT_PLT_G3","PREV_PLT_G3"),
    ("NEXT_LIVER_G3","PREV_LIVER_G3"),
    ("NEXT_ANY_G3","PREV_ANY_G3"),
]

for target,feature in pairs:

    agreement = (
        df[target] ==
        df[feature]
    ).mean()

    print()
    print(target)
    print(feature)
    print("Agreement:",round(agreement,3))
targets = [
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
    "NEXT_ANY_G3"
]

for target in targets:

    print()
    print(target)

    print(
        df[target]
        .value_counts(normalize=True)
    )

