import time
from pathlib import Path
import pandas as pd
import requests
from src.constants import DATA_DIR, USER_AGENT, BASE_URL
from src.helpers import clean_isbn


def get_json(session: requests.Session, path: str) -> dict | None:
    """Downloads one Open Library JSON document and return the json"""
    response = session.get(BASE_URL + path, timeout=20)
    time.sleep(1)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def find_work(session: requests.Session, isbn: str) -> str | None:
    """Finds the open library work id behind an edition's ISBN"""
    edition = get_json(session, f"/isbn/{isbn}.json")
    works = (edition or {}).get("works")
    return works[0]["key"] if works else None


def fetch_rating(session: requests.Session, isbn: str) -> tuple:
    """retrieve avg ratings and count if exist"""
    work = find_work(session, isbn)
    if work is None:
        return None, None, None
    summary = (get_json(session, f"{work}/ratings.json") or {}).get("summary", {})
    return work, summary.get("average"), summary.get("count")


def main(path: Path, cache_file: str = "ratings.csv") -> None:
    """Writes ratings for every ISBN, resuming from an existing file cache"""
    COLS = ["isbn", "work", "gr_rating", "gr_count"]
    cache = DATA_DIR / cache_file
    isbns = pd.read_parquet(path)["ISBN"].map(clean_isbn).dropna().unique()
    done = (
        set(pd.read_csv(cache, dtype={"isbn": str})["isbn"])
        if cache.exists()
        else set()
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for number, isbn in enumerate([i for i in isbns if i not in done], 1):
        row = pd.DataFrame([(isbn, *fetch_rating(session, isbn))], columns=COLS)
        row.to_csv(cache, mode="a", index=False, header=not cache.exists())
        if number % 20 == 0:
            print(number, "books checked")
    result = pd.read_csv(cache)
    print(
        f"{len(result)} ISBNs, {result['work'].notna().sum()} found, "
        f"{result['gr_rating'].notna().sum()} with a rating, in {cache}"
    )


if __name__ == "__main__":
    main(DATA_DIR / "02_tagged.parquet")
