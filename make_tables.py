"""Per-class tables for the dustbin run: pretrained vs each epoch of training with 'bad' as OOD.

Run from the project folder after `python3 main.py measure`:
    python3 make_tables_dustbin.py
"""
import pandas as pd

from src.config import Config
from src.data import get_classes

cfg = Config()
df = pd.read_csv(f"results/{cfg.model}/local/per_class.csv")
df = df[pd.to_numeric(df["idx"], errors="coerce").notna()].copy()   # checkpoint rows only
df["idx"] = df["idx"].astype(int)

names = get_classes() + [f"{cfg.ood_class} (dustbin)"]
df["Class"] = df["class"].apply(lambda c: names[int(c)])

df["size"] = df.apply(lambda r: f"{r['mean']:.3f} ± {r['stdev']:.3f}", axis=1)
df["acc"] = df.apply(lambda r: f"{int(r['correct'])}/{int(r['total'])}", axis=1)


def col(i):
    return "0 (pretrained, before dustbin)" if i == 0 else f"epoch {i}"


order = [n for n in names if n in set(df["Class"])]
size = df.pivot(index="Class", columns="idx", values="size").loc[order]
acc = df.pivot(index="Class", columns="idx", values="acc").loc[order]
size.columns = [col(i) for i in size.columns]
acc.columns = [col(i) for i in acc.columns]
totals = df.groupby("idx")[["correct", "total"]].sum()
acc.loc["Overall"] = [f"{int(r.correct)}/{int(r.total)}" for r in totals.itertuples()]

text = (
    "## Explanation size (mean ± stdev)\n\n"
    "The fraction of the image ReX needed for the prediction.\n\n"
    + size.fillna("-").to_markdown() + "\n\n"
    "## Accuracy (correct / total images)\n\n"
    + acc.fillna("-").to_markdown() + "\n"
)
print(text)
with open("results_tables_dustbin.md", "w") as f:
    f.write(text)
print("Saved results_tables_dustbin.md")