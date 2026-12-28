from pathlib import Path

ROOT_DIR = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()),
    Path.cwd(),
)
RAW_DATA_P = ROOT_DIR / "data/raw/bookbuddy.plain"
BASE_DATA_P = ROOT_DIR / "data/base/bookbuddy.parquet"
PROFILE_REPORT_P = ROOT_DIR / "export/profile"


COLS_TO_KEEP = [
    "Title",
    "Subtitle",
    "Series",
    "Volume",
    "Author",
    "Author (Last, First)",
    "Publisher",
    "Date Published",
    "Year Published",
    "Genre",
    "Summary",
    "Number of Pages",
    "Audio Runtime",
    "Language",
    "ISBN",
    "Favorites",
    "Rating",
    "Physical Location",
    "Status",
    "Status Incompleted Reason",
    "Date Started",
    "Date Finished",
    "Date Added",
    "Tags",
    "Notes",
    "Google VolumeID",
    "Category",
    "Wish List",
    "Activities",
]
