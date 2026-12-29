import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl
import squarify
from matplotlib.figure import Figure
from src.helpers import do_split

START_COL = "Date Started"
FINISH_COL = "Date Finished"
CATEGORY_COL = "Category"
TAG_COL = "tags_full"
GROUPS = ("Author_ld", "Series", TAG_COL)


def parse_date(column: str) -> pl.Expr:
    """Builds an expression reading a column as dates.

    Args:
        column: Name of a date, datetime, YYYY/MM/DD or YYYY-MM-DD column.

    Returns:
        A date expression, null where the value cannot be read.
    """
    return (
        pl.col(column)
        .cast(pl.String)
        .str.slice(0, 10)
        .str.replace_all("/", "-")
        .str.to_date("%Y-%m-%d", strict=False)
    )


def read_books(df: pl.DataFrame) -> pl.DataFrame:
    """Keeps the books with a readable finish date.

    Args:
        df: Books with a finish date column.

    Returns:
        The read books, with a finished date column.
    """
    return df.with_columns(finished=parse_date(FINISH_COL)).filter(
        pl.col("finished").is_not_null()
    )


def Category_counts(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Counts the books of each Category.

    Args:
        df: Books with a Category column.
        column: Name of the Category column.

    Returns:
        A frame with Category, books and share columns.
    """
    return (
        df.select(pl.col(column).cast(pl.String).fill_null("Unknown").alias("Category"))
        .group_by("Category")
        .len(name="books")
        .with_columns(share=pl.col("books") / pl.col("books").sum())
        .sort(["books", "Category"], descending=[True, False])
    )


def plot_Category(
    df: pl.DataFrame, column: str = CATEGORY_COL, relative: bool = True
) -> Figure:
    """Plots the distribution of books by Category.

    Args:
        df: Books with a Category column.
        column: Name of the Category column.
        relative: Whether to show shares instead of counts.

    Returns:
        A bar chart labelled with both counts and shares.
    """
    data = Category_counts(df, column)
    labels = [f"{n} ({s:.0%})" for n, s in zip(data["books"], data["share"])]
    figure, axes = plt.subplots(figsize=(10, 5), layout="constrained")
    bars = axes.bar(data["Category"].to_list(), data["share" if relative else "books"])
    axes.bar_label(bars, labels=labels, padding=3)
    axes.tick_params(axis="x", labelrotation=30)
    axes.set_title("Books by Category")
    axes.set_ylabel("Share of books" if relative else "Books")
    axes.margins(y=0.1)
    if relative:
        axes.yaxis.set_major_formatter("{x:.0%}")
    return figure


def monthly_counts(df: pl.DataFrame) -> pl.DataFrame:
    """Counts the books finished each month, including empty months.

    Args:
        df: Books with a finish date column.

    Returns:
        A frame with month, books and cumulative columns.
    """
    counts = (
        read_books(df)
        .group_by(month=pl.col("finished").dt.truncate("1mo"))
        .len(name="books")
    )
    if counts.is_empty():
        return counts.with_columns(cumulative=pl.col("books"))
    months = pl.date_range(
        counts["month"].min(), counts["month"].max(), "1mo", eager=True
    ).alias("month")
    return (
        months.to_frame()
        .join(counts, on="month", how="left", maintain_order="left")
        .with_columns(pl.col("books").fill_null(0))
        .with_columns(cumulative=pl.col("books").cum_sum())
    )


def plot_monthly_reads(df: pl.DataFrame, cumulative: bool = False) -> Figure:
    """Plots the books read over time.

    Args:
        df: Books with a finish date column.
        cumulative: Whether to show the running total.

    Returns:
        A line chart if cumulative, otherwise a monthly bar chart.
    """
    data = monthly_counts(df)
    months = data["month"].to_list()
    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    if cumulative:
        axes.plot(months, data["cumulative"].to_list(), marker="o")
        axes.set_title("Books read in total")
    else:
        axes.bar(months, data["books"].to_list(), width=25)
        axes.set_title("Books read per month")
    axes.set_ylabel("Books")
    axes.set_ylim(bottom=0)
    locator = mdates.AutoDateLocator()
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return figure


def tag_shares(df: pl.DataFrame, column: str, top: int) -> pl.DataFrame:
    """Computes the share of each tag among read books.

    Args:
        df: Books with a tag column and a finish date column.
        column: Name of the comma-separated tag column.
        top: Number of tags to show before grouping the rest.

    Returns:
        A frame with tag, books and share of all tag assignments.
    """
    tags = [
        tag
        for value in read_books(df)[column]
        if value
        for tag in {t.strip() for t in do_split(value)}
        if tag
    ]
    counts = (
        pl.DataFrame({"tag": tags}, schema={"tag": pl.String})
        .group_by("tag")
        .len(name="books")
        .sort(["books", "tag"], descending=[True, False])
    )
    rest = counts.slice(top)
    if not rest.is_empty():
        other = rest.select(tag=pl.lit("Other tags"), books=pl.col("books").sum())
        counts = pl.concat([counts.head(top), other], how="vertical_relaxed")
    return counts.with_columns(share=pl.col("books") / pl.col("books").sum())


def plot_tag_treemap(df: pl.DataFrame, column: str = TAG_COL, top: int = 20) -> Figure:
    """Plots the share of tags of read books as a treemap.

    Args:
        df: Books with a tag column and a finish date column.
        column: Name of the comma-separated tag column.
        top: Number of tags to show before grouping the rest.

    Returns:
        A treemap sized by the number of books per tag.
    """
    data = tag_shares(df, column, top).sort("books", descending=True)
    figure, axes = plt.subplots(figsize=(12, 8), layout="constrained")
    if not data.is_empty():
        labels = [f"{tag}\n{n} ({share:.0%})" for tag, n, share in data.iter_rows()]
        colors = plt.colormaps["tab20"].colors
        squarify.plot(
            sizes=data["books"].to_list(),
            label=labels,
            color=[colors[(2 * i + 1) % 20] for i in range(len(data))],
            pad=True,
            text_kwargs={"fontsize": 8},
            ax=axes,
        )
    axes.set_title("Tags of read books")
    axes.axis("off")
    return figure
