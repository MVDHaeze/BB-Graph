from src.constants import PROFILE_REPORT_DIR
from data_profiling import ProfileReport
import webbrowser
import argparse
from src.helpers import get_date
import pathlib as p
import polars as pl


def generate_report(path: p.Path, view: bool = True) -> None:
    """
    Generate a report of the data level, and store the html to export/profile for future reference
    Args:
        data_level: specify eithger raw or base dataset
        view: open a browser if true

    Returns:
        None:
    """
    df, file_stem = read_file(path)
    profile = ProfileReport(df, title=f"EDA BB: {get_date()}")
    p = PROFILE_REPORT_DIR / f"{file_stem}-report-{get_date()}.html"
    profile.to_file(p)
    webbrowser.open(str(p))


def read_file(path: p.Path) -> tuple[pl.DataFrame, str]:
    file_stem, file_ext = path.stem, path.suffix
    if file_ext in [".plain", ".csv"]:
        df = pl.read_csv(path)
    if file_ext == "parquet":
        df = pl.read_parquet(path)
    return (df.to_pandas(), file_stem)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default=True, help="open the report in browser")
    ap.add_argument("--path", required=True, help="step of the dataset to profile")
    args = ap.parse_args()

    generate_report(data_level=args.step, view=args.view)


if __name__ == "__main__":
    main()
