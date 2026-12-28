from datetime import datetime
import re
import pandas as pd


def get_date() -> str:
    """Returns the current date as a string."""
    return datetime.now().strftime("%Y-%m-%d")


def get_isbn13(value: str) -> str:
    """check ISBN (either 10 or 13) and convert them to ISBN13"""
    s = re.sub(r"[^0-9X]", "", str(value).upper())
    if len(s) == 10:
        core = "978" + s[:9]
        check = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core))
        s = core + str(-check % 10)
    return s if len(s) == 13 else ""


def do_split(tags):
    return (
        [t.strip() for t in str(tags).split(",") if t.strip()] if pd.notna(tags) else []
    )
