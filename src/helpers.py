from datetime import datetime
import re
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process
import polars as pl
from collections import Counter
import unicodedata


def strip_accents(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def replace_close_names(
    x: pl.Series, threshold: float = 0.8, ignore_words: tuple[str, ...] = ()
) -> pl.Series:
    ignored = {word.lower() for word in ignore_words}

    def clean(name: str) -> str:
        words = [w for w in re.findall(r"\w+", name.lower()) if w not in ignored]
        return " ".join(words) or name.lower()

    kept, mapping = [], {}
    for name, _ in Counter(x.drop_nulls().to_list()).most_common():
        match = process.extractOne(
            name,
            kept,
            scorer=Levenshtein.normalized_similarity,
            processor=clean,
            score_cutoff=threshold,
        )
        if match:
            mapping[name] = match[0]
        else:
            kept.append(name)
    return x.replace(mapping)


def get_date() -> str:
    """Returns the current date as a string"""
    return datetime.now().strftime("%Y-%m-%d")


def get_isbn13(value: str) -> str:
    """check ISBN (either 10 or 13) and convert them to ISBN13"""
    s = re.sub(r"[^0-9X]", "", str(value).upper())
    if len(s) == 10:
        core = "978" + s[:9]
        check = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core))
        s = core + str(-check % 10)
    return s if len(s) == 13 else ""


def clean_isbn(value: object) -> str | None:
    """Normalises a raw ISBN"""
    text = str(value).removesuffix(".0").replace("-", "").replace(" ", "")
    return text if len(text) in (10, 13) and text[:9].isdigit() else None


def do_split(tags):
    return (
        [t.strip() for t in str(tags).split(",") if t.strip()] if pd.notna(tags) else []
    )
