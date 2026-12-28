import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.constants import STOP_WORDS_LIST
from src.helpers import do_split


def retrieve_data(df: pl.DataFrame) -> tuple[pl.Series, pl.Series, list[list[str]]]:
    """Return each book's text, whether its summary is usable, and its own tags."""
    text = df.select(
        pl.concat_str(["Full Title", pl.col("Summary").fill_null("")], separator=". ")
    ).to_series()
    has_summary = df["Summary"].fill_null("").cast(pl.String).str.len_chars() > 50
    own_tags = [
        [] if tags is None else list(tags) for tags in df["Tags"].map_elements(do_split)
    ]
    return text, has_summary, own_tags


def encode_tags(tags: list[list[str]], min_books: int) -> tuple[np.ndarray, np.ndarray]:
    """One-hot encode the tags that appear at least `min_books` times."""
    counts = pl.Series([t for ts in tags for t in ts], dtype=pl.String).value_counts(
        name="count"
    )
    classes = counts.filter(pl.col("count") >= min_books).to_series().sort().to_list()
    known = set(classes)
    mlb = MultiLabelBinarizer(classes=classes)
    y = mlb.fit_transform([[t for t in ts if t in known] for ts in tags])
    return y, mlb.classes_


def build_model(n_jobs: int = -1):
    return make_pipeline(
        TfidfVectorizer(
            max_df=0.6,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            stop_words=STOP_WORDS_LIST,
        ),
        OneVsRestClassifier(
            LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=1000),
            n_jobs=n_jobs,
        ),
    )


def pick_tags(
    probs: np.ndarray, classes: np.ndarray, threshold: float, max_tags: int
) -> list[list[str]]:
    """For each row, the most probable tags that reach the threshold."""
    best = np.argsort(-probs, axis=1)[:, :max_tags]
    keep = np.take_along_axis(probs, best, axis=1) >= threshold
    return [classes[b[k]].tolist() for b, k in zip(best, keep)]


def report_quality(guesses: list[list[str]], truth: list[list[str]]) -> None:
    """Print precision and recall of the suggestions."""
    hits = sum(len(set(g) & set(t)) for g, t in zip(guesses, truth))
    n_guessed = sum(map(len, guesses))
    n_true = sum(len(set(t)) for t in truth)
    print(
        f"Tag model: {hits / max(n_guessed, 1):.0%} of suggestions match "
        f"your tags, finding {hits / max(n_true, 1):.0%} of them"
    )


def suggest_tags(df, min_books=8, threshold=0.5, max_tags=7, evaluate=True):
    """Suggest tags for books from their summary (and full title), learned from tagged books.

    Returns a Series of comma-separated suggestions, without tags a book already has.
    Set evaluate=False to skip cross-validation, which is most of the run time.
    """
    text, has_summary, own = retrieve_data(df)
    usable = has_summary.fill_null(False).to_numpy()
    train = usable & np.array([bool(tags) for tags in own])

    train_text = text.filter(train)
    train_tags = [tags for tags, is_train in zip(own, train) if is_train]
    y, classes = encode_tags(train_tags, min_books)
    model = build_model()

    if evaluate:
        cv = KFold(5, shuffle=True, random_state=0)
        probs = cross_val_predict(model, train_text, y, cv=cv, method="predict_proba")
        report_quality(pick_tags(probs, classes, threshold, max_tags), train_tags)

    model.fit(train_text, y)
    probs = model.predict_proba(text.filter(usable))

    out = [""] * len(df)
    picked = pick_tags(probs, classes, threshold, max_tags)
    for i, tags in zip(np.flatnonzero(usable), picked):
        out[i] = ",".join(t for t in tags if t not in own[i])

    return pl.Series("suggested_tags", out)
