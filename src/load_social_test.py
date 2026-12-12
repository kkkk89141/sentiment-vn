"""Load and verify the doubly-annotated Vietnamese social-media holdout dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

DEFAULT_SOCIAL_PATH = Path("data/social_test_pilot.csv")


def load_and_verify_social_holdout(
    csv_path: str | Path = DEFAULT_SOCIAL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load social holdout, compute Cohen's Kappa, and print label/flag distributions."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tập social holdout: {path}")

    df = pd.read_csv(path)

    print("=== THỐNG KÊ TRẠNG THÁI GÁN NHÃN ===")
    print(df["annotation_status"].value_counts())

    valid_annot = df[df["annotation_status"].isin(["labeled", "ambiguous"])].dropna(
        subset=["annotator_1", "annotator_2"]
    )
    kappa = float(
        cohen_kappa_score(
            valid_annot["annotator_1"].astype(int),
            valid_annot["annotator_2"].astype(int),
        )
    )
    print(f"\n>> Hệ số đồng thuận Cohen's Kappa (trên {len(valid_annot)} mẫu): {kappa:.4f}")

    df_eval = df[df["annotation_status"] == "labeled"].copy().reset_index(drop=True)
    df_eval["adjudicated_label"] = df_eval["adjudicated_label"].astype(int)

    print(f"\n=== PHÂN BỐ NHÃN TẬP LABELED ({len(df_eval)} MẪU) ===")
    print(df_eval["adjudicated_label"].value_counts().sort_index())

    all_flags = df_eval["flags"].dropna().astype(str).str.split("|").explode()
    all_flags = all_flags[all_flags.str.strip().ne("")]
    print("\n=== THỐNG KÊ CÁC NHÓM HIỆN TƯỢNG NGÔN NGỮ (FLAGS) ===")
    print(all_flags.value_counts())

    df_ambiguous = df[df["annotation_status"] == "ambiguous"].copy().reset_index(drop=True)
    return df_eval, df_ambiguous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_SOCIAL_PATH,
        help="Đường dẫn tới file CSV social holdout.",
    )
    args = parser.parse_args()
    load_and_verify_social_holdout(args.csv)


if __name__ == "__main__":
    main()
