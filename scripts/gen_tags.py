import re
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from sentence_transformers import SentenceTransformer
from src.constants import FRENCH_WORDS, ENGLISH_WORDS
from src.helpers import do_split, strip_accents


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


def split_authors(value: str) -> list[str]:
    """One feature per author, keeping each full name together."""
    return [a.strip().casefold() for a in re.split("[&;]", value) if a.strip()]


def series_name(value: str) -> list[str]:
    """The series as one feature, without a trailing number such as #2 or [2]."""
    name = re.sub(r"\s*[\[(#]\s*[\d.]+\s*[\])]?\s*$", "", value)
    return [name.strip().casefold()] if name.strip() else []


def build_features(df: pl.DataFrame, text: pl.Series) -> pl.DataFrame:
    """The inputs of the TF-IDF model: text, author and series."""
    return df.select(
        text.alias("text"),
        pl.col("Author").cast(pl.String).fill_null("").alias("author"),
        pl.col("Series").cast(pl.String).fill_null("").alias("series"),
    )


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


STOP_WORDS_LIST = sorted(
    {strip_accents(w) for w in (ENGLISH_WORDS + FRENCH_WORDS).split()}
)


def build_model(n_jobs: int = -1):
    words = TfidfVectorizer(
        max_df=0.6,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words=STOP_WORDS_LIST,
    )
    features = ColumnTransformer(
        [
            ("text", words, "text"),
            ("author", CountVectorizer(analyzer=split_authors, binary=True), "author"),
            ("series", CountVectorizer(analyzer=series_name, binary=True), "series"),
        ]
    )
    return make_pipeline(
        features,
        OneVsRestClassifier(
            LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=1000),
            n_jobs=n_jobs,
        ),
    )


def embed_texts(texts: list[str], chunk_words: int = 80) -> np.ndarray:
    """Embed each text as the mean of its chunks, so long summaries aren't cut off."""
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found: check the driver and your PyTorch build")

    chunks, owners = [], []
    for i, text in enumerate(texts):
        words = text.split()
        for start in range(0, max(len(words), 1), chunk_words):
            chunks.append(" ".join(words[start : start + chunk_words]))
            owners.append(i)

    encoder = SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2", device="cuda"
    )
    vectors = encoder.encode(chunks, batch_size=64, normalize_embeddings=True)

    out = np.zeros((len(texts), vectors.shape[1]))
    np.add.at(out, owners, vectors)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)


def predict(model, x_train, y, x_new, evaluate: bool):
    """Return cross-validated probabilities (or None) and probabilities for x_new."""
    cv_probs = None
    if evaluate:
        cv = KFold(5, shuffle=True, random_state=0)
        cv_probs = cross_val_predict(model, x_train, y, cv=cv, method="predict_proba")
    model.fit(x_train, y)
    return cv_probs, model.predict_proba(x_new)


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
        f"Tag model: precision {hits / max(n_guessed, 1):.0%}, "
        f"recall {hits / max(n_true, 1):.0%}"
    )


def suggest_tags(
    df,
    min_books=5,
    threshold=0.5,
    max_tags=7,
    evaluate=True,
    tfidf_weight=0.3,
    embed_alpha=1,
):
    """Suggest tags for books from their summary (and full title), learned from tagged books.

    Returns a Series of comma-separated suggestions, without tags a book already has.
    Set evaluate=False to skip cross-validation.
    tfidf_weight sets the share of the TF-IDF model; embeddings get the rest.
    """
    text, has_summary, own = retrieve_data(df)
    usable = has_summary.fill_null(False).to_numpy()
    train = usable & np.array([bool(tags) for tags in own])

    inputs = build_features(df, text)
    train_tags = [tags for tags, is_train in zip(own, train) if is_train]
    y, classes = encode_tags(train_tags, min_books)
    tfidf_cv, tfidf_new = predict(
        build_model(), inputs.filter(train), y, inputs.filter(usable), evaluate
    )

    vectors = embed_texts(text.filter(usable).to_list())
    classifier = OneVsRestClassifier(
        LogisticRegression(alpha=embed_alpha, class_weight="balanced", max_iter=1000),
        n_jobs=-1,
    )
    emb_cv, emb_new = predict(classifier, vectors[train[usable]], y, vectors, evaluate)

    weights = [tfidf_weight, 1 - tfidf_weight]
    if evaluate:
        cv_probs = np.average([tfidf_cv, emb_cv], axis=0, weights=weights)
        report_quality(pick_tags(cv_probs, classes, threshold, max_tags), train_tags)
    probs = np.average([tfidf_new, emb_new], axis=0, weights=weights)

    out = [""] * len(df)
    picked = pick_tags(probs, classes, threshold, max_tags)
    for i, tags in zip(np.flatnonzero(usable), picked):
        out[i] = ",".join(t for t in tags if t not in own[i])

    return pl.Series("suggested_tags", out)
