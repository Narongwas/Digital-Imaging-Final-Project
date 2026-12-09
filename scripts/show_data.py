"""Show 100 rows of the dataset as pandas tables: random rows of metadata.csv (what train and
evaluate read) and of its test split, then the first rows of OSV-5M's own train.csv and test.csv
(all their columns: coordinates, region, climate...). In VS Code, "Run Cell" above each # %% shows the table in the Interactive
window; from a terminal: uv run python scripts/show_data.py"""

# %%
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download
from IPython.display import display

ROWS = 100
pd.set_option(
    "display.max_rows", ROWS, "display.max_columns", None, "display.width", 200
)
# The Interactive window runs in scripts/, a terminal usually in the project root.
ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists()
)

# %% metadata.csv: what train and evaluate read
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    data_dir = yaml.safe_load(f)["data_dir"]
# keep_default_na=False: "NA" is Namibia's code, not a missing value.
df = pd.read_csv(ROOT / data_dir / "metadata.csv", keep_default_na=False)
print(df.shape, df["split"].value_counts().to_dict())
display(df.sample(ROWS, random_state=42))

# %% metadata.csv, test split only: what evaluate scores
display(df[df["split"] == "test"].sample(ROWS, random_state=42))

# %% OSV-5M's train.csv, all columns
path = hf_hub_download("osv5m/osv5m", "train.csv", repo_type="dataset")
# The first rows, not a random sample: sampling would read all ~5M rows into RAM.
osv = pd.read_csv(path, nrows=ROWS, keep_default_na=False)
display(osv)

# %% OSV-5M's test.csv, all columns
path = hf_hub_download("osv5m/osv5m", "test.csv", repo_type="dataset")
osv_test = pd.read_csv(path, nrows=ROWS, keep_default_na=False)
display(osv_test)
