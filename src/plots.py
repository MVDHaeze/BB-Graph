from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl
import squarify
from matplotlib.figure import Figure
from src.helpers import do_split

START_COL = "Date Started"
FINISH_COL = "Date Finished"
STATUS_COL = "Status"
TAG_COL = "tags_full"
GROUPS = ("Author_ld", "Series", TAG_COL)


def count_books(
    df: pl.DataFrame, col: str, *, split: bool = False, top: int | None = None
) -> pl.DataFrame:
    """Counts the books of each distinct value in a column"""
    values = df[col].cast(pl.String)
    if split:
        items = [
            item
            for value in values.drop_nulls()
            for item in {part.strip() for part in do_split(value)}
            if item
        ]
    else:
        items = values.fill_null("Unknown").to_list()

    counts = (
        pl.DataFrame({"value": items}, schema={"value": pl.String})
        .group_by("value")
        .len(name="books")
        .sort(["books", "value"], descending=[True, False])
    )
    if top is not None and counts.height > top:
        other = counts.slice(top).select(
            value=pl.lit("Other"), books=pl.col("books").sum()
        )
        counts = pl.concat([counts.head(top), other], how="vertical_relaxed")
    return counts.with_columns(share=pl.col("books") / pl.col("books").sum())


def plot_distribution(
    df: pl.DataFrame,
    col: str,
    *,
    kind: Literal["bar", "treemap"] = "bar",
    split: bool = False,
    top: int | None = None,
    read_only: bool = False,
    relative: bool = True,
) -> None:
    """Plots the distribution of books over the values of a column"""
    data = count_books(df, col, split=split, top=top)
    title = f"{'Read books' if read_only else 'Books'} by {col}"
    size = (12, 8) if kind == "treemap" else (10, 5)
    figure, axes = plt.subplots(figsize=size, layout="constrained")
    axes.set_title(title)

    if kind == "treemap":
        axes.axis("off")
        if data.is_empty():
            return figure
        data = data.sort("books", descending=True)
        colors = plt.colormaps["tab20"].colors
        squarify.plot(
            sizes=data["books"].to_list(),
            label=[f"{v}\n{n} ({s:.0%})" for v, n, s in data.iter_rows()],
            color=[colors[(2 * i + 1) % 20] for i in range(data.height)],
            pad=True,
            text_kwargs={"fontsize": 8},
            ax=axes,
        )
        return figure

    bars = axes.bar(data["value"].to_list(), data["share" if relative else "books"])
    labels = [f"{n} ({s:.0%})" for n, s in zip(data["books"], data["share"])]
    axes.bar_label(bars, labels=labels, padding=3)
    axes.tick_params(axis="x", labelrotation=30)
    axes.set_ylabel("Share of books" if relative else "Books")
    axes.margins(y=0.1)
    if relative:
        axes.yaxis.set_major_formatter("{x:.0%}")


def monthly_counts(df: pl.DataFrame) -> pl.DataFrame:
    """Counts the books finished each month, including empty months.

    Args:
        df: Books with a status column and a finish date column of type Date.

    Returns:
        A frame with month, books and cumulative columns.
    """
    counts = (
        df.drop_nulls(FINISH_COL)
        .group_by(month=pl.col(FINISH_COL).dt.truncate("1mo"))
        .len(name="books")
    )
    if not counts.is_empty():
        months = pl.date_range(
            counts["month"].min(), counts["month"].max(), "1mo", eager=True
        ).alias("month")
        counts = (
            months.to_frame()
            .join(counts, on="month", how="left", maintain_order="left")
            .with_columns(pl.col("books").fill_null(0))
        )
    return counts.with_columns(cumulative=pl.col("books").cum_sum())


def plot_monthly_reads(df: pl.DataFrame, cumulative: bool = False) -> Figure:
    """Plots the books read over time."""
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
