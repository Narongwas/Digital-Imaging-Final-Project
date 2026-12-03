"""Checks for the OSV-5M sampling and val split, on made-up rows (no download).

Run: uv run python tests/test_data.py (pytest also collects the test_ functions).
"""

import pandas as pd

from dig_image_project.data.osv5m import cap_for, country_name, sample, val_sequences


def rows(counts: dict[str, int], per_sequence: int) -> pd.DataFrame:
    """counts[country] images, in sequences of per_sequence frames."""
    return pd.DataFrame(
        [
            {"id": f"{c}{i}", "country": c, "sequence": f"{c}-{i // per_sequence}"}
            for c, n in counts.items()
            for i in range(n)
        ]
    )


def test_cap_fills_total_and_keeps_small_countries():
    counts = pd.Series({"SG": 5, "TH": 100, "US": 1000})
    assert cap_for(counts, 300) == 195  # 5 + 100 + 195
    assert cap_for(counts, 10_000) == 1000  # enough for everything

    df = rows({"SG": 5, "TH": 100, "US": 1000}, per_sequence=10)
    small, large = sample(df, 300, seed=0), sample(df, 600, seed=0)
    assert len(small) == 300
    assert small["country"].value_counts().to_dict() == {"US": 195, "TH": 100, "SG": 5}
    assert set(small["id"]) <= set(large["id"])  # raising num_images only adds images


def test_val_takes_whole_sequences_and_leaves_train_in_every_country():
    df = rows({"AD": 3, "TH": 200, "US": 400}, per_sequence=4)
    df.loc[df["id"] == "TH0", "sequence"] = "US-0"  # a sequence crossing a border
    val = val_sequences(df, share=0.125, seed=0)
    is_val = df["sequence"].isin(val)
    train_seqs = set(df.loc[~is_val, "sequence"])
    assert not train_seqs & val
    assert "US-0" not in val
    assert set(df.loc[~is_val, "country"]) == {"AD", "TH", "US"}
    for country, n in df["country"].value_counts().items():
        assert is_val[df["country"] == country].sum() <= 0.125 * n


def test_country_names():
    assert country_name("KR") == "South Korea"
    assert country_name("XK") == "Kosovo"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
