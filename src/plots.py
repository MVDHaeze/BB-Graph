from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure
from src.helpers import do_split
from src.constants import PLOT_EXPORT_DIR


def count_books(df: pl.DataFrame, col: str, *, top: int | None = None) -> pl.DataFrame:
    """Counts the books of each distinct value in a column"""
    values = df[col].cast(pl.String)
    LIST_TO_SPLIT = ["Tags", "tags_extended", "tags_full", "suggested_tags"]
    if col in LIST_TO_SPLIT:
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
    top: int | None = None,
    read_only: bool = False,
    relative: bool = True,
    save: bool = True,
) -> None:
    """Plots the distribution of books over the values of a column"""
    data = count_books(df, col, top=top)
    title = f"{'Read books' if read_only else 'Books'} by {col}"
    size = (10, 5)
    figure, axes = plt.subplots(figsize=size, layout="constrained")
    axes.set_title(title)
    bars = axes.bar(data["value"].to_list(), data["share" if relative else "books"])
    labels = [f"{n} ({s:.0%})" for n, s in zip(data["books"], data["share"])]
    axes.bar_label(bars, labels=labels, padding=3)
    axes.tick_params(axis="x", labelrotation=30)
    axes.set_ylabel("Share of books" if relative else "Books")
    axes.margins(y=0.1)
    if relative:
        axes.yaxis.set_major_formatter("{x:.0%}")
    if save:
        plt.savefig(
            PLOT_EXPORT_DIR / f"{plot_distribution.__name__}-{col}-top-{top}.png"
        )


def monthly_counts(df: pl.DataFrame) -> pl.DataFrame:
    """Counts the books finished each month, including empty months"""
    counts = (
        df.drop_nulls("Date Finished")
        .group_by(month=pl.col("Date Finished").dt.truncate("1mo"))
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


def plot_monthly_reads(
    df: pl.DataFrame, cumulative: bool = False, save: bool = False
) -> None:
    """Plots the books read over time."""
    data = monthly_counts(df)
    if data.is_empty():
        print("No books with a finished date to plot.")
        return
    months = data["month"].to_list()
    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    if cumulative:
        values = data["cumulative"].to_list()
        axes.plot(months, values, marker="o")
        axes.set_title("Books read in total")
    else:
        values = data["books"].to_list()
        axes.bar(months, values, width=25)
        axes.set_title("Books read per month")
    axes.set_ylabel("Books")
    axes.set_ylim(bottom=0)
    axes.yaxis.grid(True, linestyle="--", alpha=0.5)
    axes.xaxis.grid(True, linestyle="--", alpha=0.5)
    axes.set_axisbelow(True)
    locator = mdates.AutoDateLocator()
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if save:
        plt.savefig(
            PLOT_EXPORT_DIR / f"{plot_monthly_reads.__name__}-cum-{cumulative}.png"
        )
