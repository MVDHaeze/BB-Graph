from src.constants import *
from data_profiling import ProfileReport
import pandas as pd
import webbrowser
from datetime import datetime
import argparse


def generate_report(data_level: str, view: bool):
    if data_level == "raw":
        df = pd.read_csv(RAW_DATA_P)
    if data_level == "base":
        df = pd.read_parquet(BASE_DATA_P)
    timestamp = datetime.now().strftime("%Y-%m-%d")
    profile = ProfileReport(df, title=f"EDA BB: {timestamp}")
    p = PROFILE_REPORT_P / f"{data_level}/report-{timestamp}.html"
    profile.to_file(p)
    webbrowser.open(str(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default=True, help="open the report in browser")
    ap.add_argument("--step", default="raw", help="step of the dataset to profile")
    args = ap.parse_args()

    generate_report(data_level=args.step, view=args.view)


if __name__ == "__main__":
    main()
