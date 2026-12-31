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
    relative: bool = True,
    save: bool = True,
    opt_name: str | None = None,
) -> None:
    """Plots the distribution of books over the values of a column"""
    data = count_books(df, col, top=top)
    title = f"{opt_name or 'Books'} by {col}{f' (top: {top})' if top else ''}"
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
        plot = f"{plot_distribution.__name__}"
        what = f"-{col}" if col else ""
        topk = f"-top-{top}" if top else ""
        plt.savefig(PLOT_EXPORT_DIR / f"{plot}-{opt_name}{what}{topk}.png")


def monthly_counts(df: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    """Counts the books finished each month, including empty months,
    optionally split by the column `by`."""
    finished = df.drop_nulls("Date Finished")
    keys = [] if by is None else [by]
    if by is not None:
        finished = finished.with_columns(
            pl.col(by).cast(pl.String).fill_null("Unknown")
        )

    counts = finished.group_by(
        pl.col("Date Finished").dt.truncate("1mo").alias("month"), *keys
    ).len(name="books")

    if not counts.is_empty():
        grid = (
            pl.date_range(
                counts["month"].min(), counts["month"].max(), "1mo", eager=True
            )
            .alias("month")
            .to_frame()
        )
        if by is not None:
            grid = grid.join(counts.select(by).unique(), how="cross")
        counts = grid.join(counts, on=["month", *keys], how="left").with_columns(
            pl.col("books").fill_null(0)
        )

    counts = counts.sort("month", *keys)
    total = pl.col("books").cum_sum()
    if by is not None:
        total = total.over(by)
    return counts.with_columns(cumulative=total)


def plot_monthly_reads(
    df: pl.DataFrame,
    cumulative: bool = False,
    by: str | None = None,
    save: bool = False,
    opt_name: str | None = None,
) -> None:
    """Plots the books read over time, optionally split by the column `by`."""
    data = monthly_counts(df, by)
    title = f"{opt_name or 'Books'} by {by if by else ''}{f' (cumulative)' if cumulative else ' (not cumulative)'}"
    if data.is_empty():
        print("No books with a finished date to plot.")
        return

    column = "cumulative" if cumulative else "books"
    if by is None:
        months = data["month"].to_list()
        series = {"Books": data[column].to_list()}
    else:
        wide = data.pivot(on=by, index="month", values=column).sort("month")
        months = wide["month"].to_list()
        order = (
            data.group_by(by)
            .agg(pl.col("books").sum())
            .sort("books", by, descending=[True, False])[by]
        )
        series = {name: wide[name].to_list() for name in order}

    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    if len(series) > 10:
        axes.set_prop_cycle(color=plt.colormaps["tab20"].colors)

    if cumulative:
        axes.stackplot(months, *series.values(), labels=series.keys(), alpha=0.8)
        axes.set_title(title)
    else:
        bottom = [0] * len(months)
        for name, values in series.items():
            axes.bar(months, values, width=25, bottom=bottom, label=name)
            bottom = [b + v for b, v in zip(bottom, values)]
        axes.set_title(title)

    if by is not None:
        figure.legend(title=by, loc="outside right upper", reverse=True)

    axes.set_ylabel("Books")
    axes.set_ylim(bottom=0)
    axes.yaxis.grid(True, linestyle="--", alpha=0.5)
    axes.xaxis.grid(True, linestyle="--", alpha=0.5)
    axes.set_axisbelow(True)
    locator = mdates.AutoDateLocator()
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    if save:
        byw = f"-by-{by}" if by else ""
        cum = f"cum-{cumulative}"
        name = f"{plot_monthly_reads.__name__}"
        figure.savefig(PLOT_EXPORT_DIR / f"{name}-{opt_name}{cum}{byw}.png")
