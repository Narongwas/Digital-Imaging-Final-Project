"""Build the data folder from OpenStreetView-5M (osv5m/osv5m on Hugging Face), for `prepare-data`.

Every country in OSV-5M's train.csv is a class. `num_images` is split by train_size / val_size
(test gets the rest): train and val come from OSV-5M's train.csv, test from its test.csv (the
two share no Mapillary sequence). Each part takes up to one cap of images per country, at random,
so small countries keep all of theirs. Val takes whole sequences, so neighbouring frames never
land in both train and val.

Writes <data_dir>/metadata.csv and <data_dir>/images/<COUNTRY_CODE>/<id>.jpg. Only the sampled
images are downloaded, by HTTP range requests into OSV-5M's zips. Images already on disk are
skipped, so an interrupted run resumes and a larger num_images downloads only the new images.
"""

import os
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, hf_hub_url
from huggingface_hub.utils import get_session
from tqdm.auto import tqdm

from dig_image_project.config import Config

REPO = "osv5m/osv5m"


def read_osv_csv(name: str) -> pd.DataFrame:
    """id, country, sequence of every image in OSV-5M's train.csv or test.csv (cached after the first download)."""
    path = hf_hub_download(REPO, name, repo_type="dataset")
    # keep_default_na=False: "NA" is Namibia's country code, not a missing value.
    return pd.read_csv(
        path,
        usecols=["id", "country", "sequence"],
        dtype=str,
        keep_default_na=False,
    )


def country_name(code: str) -> str:
    """Common English name, for the zero-shot prompts."""
    if code == "XK":  # Kosovo has no ISO 3166 code, so pycountry lacks it
        return "Kosovo"
    country = pycountry.countries.get(alpha_2=code)
    return getattr(country, "common_name", country.name)


def cap_for(counts: pd.Series, total: int) -> int:
    """Largest per-country cap whose capped counts sum to at most total."""
    lo, hi = 0, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counts.clip(upper=mid).sum() <= total:
            lo = mid
        else:
            hi = mid - 1
    return lo


def sample(df: pd.DataFrame, total: int, seed: int) -> pd.DataFrame:
    """Up to one cap of random images per country, at most total in all. A larger total gives a superset."""
    cap = cap_for(df["country"].value_counts(), total)
    if cap == 0:
        raise ValueError(
            f"num_images is too small to take an image from each of the "
            f"{df['country'].nunique()} countries"
        )
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled[shuffled.groupby("country").cumcount() < cap]


def val_sequences(df: pd.DataFrame, share: float, seed: int) -> set[str]:
    """Whole sequences for val: per country, random sequences up to `share` of its images."""
    one_country = df.groupby("sequence")["country"].nunique() == 1
    rng = np.random.default_rng(seed)
    val = set()
    for _, country in df.groupby("country"):
        sizes = country["sequence"].value_counts()
        # < len(country), so train keeps at least one sequence
        budget = share * len(country)
        for seq in rng.permutation(sizes.index.to_numpy()):
            # A sequence that crosses a border stays in train, so no country loses train images.
            if one_country[seq] and sizes[seq] <= budget:
                val.add(seq)
                budget -= sizes[seq]
    return val


def download(files: dict[str, Path], workers: int = 48) -> None:
    """Copy OSV-5M images (id -> destination file) out of the remote zips."""
    fs = HfFileSystem()
    zips = sorted(
        f
        for f in HfApi().list_repo_files(REPO, repo_type="dataset")
        if f.endswith(".zip")
    )

    def members(zip_path: str) -> list[zipfile.ZipInfo]:
        # zipfile reads only the zip's central directory (a few MB) through range requests.
        with fs.open(f"datasets/{REPO}/{zip_path}", "rb", block_size=1 << 22) as f:
            return [
                i
                for i in zipfile.ZipFile(f).infolist()
                if Path(i.filename).stem in files
            ]

    with ThreadPoolExecutor(8) as pool:
        found = dict(
            zip(
                zips,
                tqdm(pool.map(members, zips), total=len(zips), desc="Zip indexes"),
            )
        )
    absent = set(files) - {Path(i.filename).stem for m in found.values() for i in m}
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} sampled images are in no OSV-5M zip, e.g. {next(iter(absent))}"
        )

    session = get_session()
    bar = tqdm(total=len(files), desc="Images")
    for zip_path, infos in found.items():
        if not infos:
            continue
        # Resolve the zip's signed CDN URL once (valid for hours): the hub rate-limits per-file requests.
        url = hf_hub_url(REPO, zip_path, repo_type="dataset")
        head = session.head(url, follow_redirects=False)
        if not head.is_redirect:
            head.raise_for_status()
        url = head.headers.get("location", url)

        def fetch(info: zipfile.ZipInfo, url=url, zip_path=zip_path) -> None:
            # Local header (30 B) + name + extra field (assumed < 1 KiB) + data, in one request.
            start = info.header_offset
            end = start + 30 + len(info.filename) + 1024 + info.compress_size
            for attempt in range(3):
                try:
                    raw = (
                        session.get(url, headers={"Range": f"bytes={start}-{end - 1}"})
                        .raise_for_status()
                        .content
                    )
                    break
                except Exception:
                    if attempt == 2:
                        raise
            skip = (
                30
                + int.from_bytes(raw[26:28], "little")
                + int.from_bytes(raw[28:30], "little")
            )
            data = raw[skip : skip + info.compress_size]
            if zlib.crc32(data) != info.CRC:  # also catches a compressed member
                raise ValueError(
                    f"{info.filename} in {zip_path} did not download intact"
                )
            dest = files[Path(info.filename).stem]
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Per-process name: two runs on one data_dir must not share a half-written file.
            part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
            part.write_bytes(data)
            part.replace(dest)  # never a half-written .jpg, which a rerun would skip
            bar.update()

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch, infos))
    bar.close()


def prepare(cfg: Config) -> pd.DataFrame:
    """Sample, split and download; write <data_dir>/metadata.csv. Returns its rows."""
    root = Path(cfg.data_dir)
    osv_train, osv_test = read_osv_csv("train.csv"), read_osv_csv("test.csv")
    fit_share = cfg.train_size + cfg.val_size
    pool_size = round(cfg.num_images * fit_share)

    pool = sample(osv_train, pool_size, cfg.seed)
    val = val_sequences(pool, cfg.val_size / fit_share, cfg.seed)
    pool = pool.assign(split=np.where(pool["sequence"].isin(val), "val", "train"))
    # A country found only in test.csv cannot be learned, so its images are left out.
    test = sample(
        osv_test[osv_test["country"].isin(pool["country"])],
        cfg.num_images - pool_size,
        cfg.seed,
    ).assign(split="test")

    df = pd.concat([pool, test], ignore_index=True).rename(
        columns={"country": "country_code"}
    )
    codes = sorted(df["country_code"].unique())
    df["country_name"] = df["country_code"].map(country_name)
    df["label"] = df["country_code"].map({c: i for i, c in enumerate(codes)})
    df["file_name"] = "images/" + df["country_code"] + "/" + df["id"] + ".jpg"

    todo = {
        i: root / f
        for i, f in zip(df["id"], df["file_name"])
        if not (root / f).exists()
    }
    print(f"{len(df)} images from {len(codes)} countries, {len(todo)} to download")
    if todo:
        download(todo)
    df = df[["file_name", "country_code", "country_name", "label", "sequence", "split"]]
    df.to_csv(root / "metadata.csv", index=False)
    print(df["split"].value_counts().to_string())
    print("Wrote", root / "metadata.csv")
    return df
