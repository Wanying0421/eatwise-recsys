"""One temporal split shared by the whole team (no leakage, Q3).

The split is computed ONCE from the ratings and saved as data/processed/split.json.
Everyone (evaluation, click rounds, training) assigns rows with `assign_split`,
so the training data can never contain a test-period interaction.

Food.com dates have day precision, so the cut is made on whole days:
every rating of a given day lands in the same part (train, val or test).

    train : day <  train_end
    val   : train_end <= day < val_end
    test  : day >= val_end

Usage (from the repository root):

    python -m src.eval.split --ratings data/processed/ratings.csv      # writes data/processed/split.json

If data/processed/data_report.json contains "split_start" (written by
src/data/preprocess.py), those boundaries are used, so the data pipeline,
the evaluation and the training share exactly the same split.

In other modules (e.g. train.py, on the click rounds):

    from src.eval.split import load_split, assign_split
    cut = load_split()                       # data/processed/split.json
    rounds["split"] = assign_split(rounds, cut)
    train_rounds = rounds[rounds["split"] == "train"]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # remaining 15% = test
DEFAULT_SPLIT_PATH = Path("data/processed/split.json")
DEFAULT_REPORT_PATH = Path("data/processed/data_report.json")


def split_from_report(path: str | Path = DEFAULT_REPORT_PATH) -> dict | None:
    """The split already chosen by the data pipeline (data_report.json "split_start"), if any.

    preprocess.py picks the platform catalog from training popularity with this
    split, so evaluation and training MUST use the same boundaries.
    """
    path = Path(path)
    if not path.exists():
        return None
    start = json.loads(path.read_text()).get("split_start")
    if not start or "val" not in start or "test" not in start:
        return None
    return {"train_end": str(pd.Timestamp(start["val"]).date()), "val_end": str(pd.Timestamp(start["test"]).date()),
            "source": str(path),
            "rule": "train: day < train_end; val: train_end <= day < val_end; test: day >= val_end"}


def _days(timestamps: pd.Series) -> pd.Series:
    return pd.to_datetime(timestamps).dt.normalize()


def compute_split(df: pd.DataFrame, train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC) -> dict:
    """Day boundaries so that about 70 / 15 / 15 % of the ratings fall in train / val / test."""
    days = _days(df["timestamp"]).sort_values().reset_index(drop=True)
    n = len(days)
    if n < 3:
        raise ValueError("Need at least 3 ratings to split.")
    train_end = days.iloc[int(n * train_frac)]
    val_end = days.iloc[int(n * (train_frac + val_frac))]
    if val_end <= train_end:  # very short time range: move val_end one day later
        val_end = train_end + pd.Timedelta(days=1)
    return {"train_end": str(train_end.date()), "val_end": str(val_end.date()),
            "train_frac": train_frac, "val_frac": val_frac,
            "rule": "train: day < train_end; val: train_end <= day < val_end; test: day >= val_end"}


def assign_split(df: pd.DataFrame, cut: dict, ts_col: str = "timestamp") -> pd.Series:
    """'train' / 'val' / 'test' for every row of df (ratings, click rounds, events...)."""
    days = _days(df[ts_col])
    train_end, val_end = pd.Timestamp(cut["train_end"]), pd.Timestamp(cut["val_end"])
    part = pd.Series("val", index=df.index)
    part[days < train_end] = "train"
    part[days >= val_end] = "test"
    return part


def split_frames(df: pd.DataFrame, cut: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    part = assign_split(df, cut)
    train, val, test = df[part == "train"], df[part == "val"], df[part == "test"]
    # No-leakage check: every training rating is strictly earlier than every test rating.
    if len(train) and len(test):
        assert _days(train["timestamp"]).max() < _days(test["timestamp"]).min(), "temporal leakage!"
    return train, val, test


def save_split(cut: dict, path: str | Path = DEFAULT_SPLIT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cut, indent=2))


def load_split(path: str | Path = DEFAULT_SPLIT_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create it with: python -m src.eval.split --ratings data/processed/ratings.csv")
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and save the shared temporal split")
    parser.add_argument("--ratings", default="data/processed/ratings.csv")
    parser.add_argument("--out", default=str(DEFAULT_SPLIT_PATH))
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="data_report.json of the data pipeline")
    args = parser.parse_args()

    df = pd.read_csv(args.ratings, parse_dates=["timestamp"])
    cut = split_from_report(args.report)
    if cut:
        print(f"Using the split of the data pipeline ({args.report}).")
    else:
        print("No split in the data report: computing 70/15/15 on whole days.")
        cut = compute_split(df)
    train, val, test = split_frames(df, cut)
    save_split(cut, args.out)
    n = len(df)
    print(json.dumps(cut, indent=2))
    print(f"train={len(train):,} ({len(train)/n:.1%})  val={len(val):,} ({len(val)/n:.1%})  test={len(test):,} ({len(test)/n:.1%})")
    print(f"Leakage check passed: last train day {train['timestamp'].max().date()} < first test day {test['timestamp'].min().date()}")
    expected = json.loads(Path(args.report).read_text()).get("split_ratings") if Path(args.report).exists() else None
    if expected:
        same = expected == {"train": len(train), "val": len(val), "test": len(test)}
        print(f"Same counts as the data report {expected}: {'YES' if same else 'NO - tell the Data Engineer'}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
