from collections import Counter
from itertools import combinations
from typing import Any, Hashable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import pandas as pd
from networkx import Graph

from src.constants import GRAPH_EXPORT_FOLDER
from src.helpers import get_date, do_split


class GenerateGraph:
    def __init__(
        self,
        path: object,
        min_books: int = 8,
        min_shared: int = 4,
        top_links: int = 3,
        exclude_wishlisted: bool = True,
        exclude_unread: bool = True,
        tags_col_name: str = "Tags",
    ) -> None:
        self.path = path
        self.min_books = min_books
        self.min_shared = min_shared
        self.top_links = top_links
        self.graph = None
        self.count = Counter()
        self.communities = []
        self.n_books = None
        self.exclude_wishlisted = exclude_wishlisted
        self.exclude_unread = exclude_unread
        self.tags_col_name = tags_col_name

    def compute(self):
        """Compute edges and nodes using Jaccard similarity + build communities with Louvain method."""
        df = pd.read_parquet(self.path)
        if self.exclude_wishlisted:
            df = df[df["Wish List"] == 0]
        if self.exclude_unread:
            df = df[df["Status"].isin(["Read", "Unfinished"])]
        tags = df[self.tags_col_name].fillna("").map(do_split)
        self.n_books = df.shape[0]
        self.count = Counter(tag for tag_list in tags for tag in tag_list)
        pairs = Counter(
            pair for tag_list in tags for pair in combinations(sorted(tag_list), 2)
        )

        G = nx.Graph()
        G.add_nodes_from(t for t, n in self.count.items() if n >= self.min_books)
        for (a, b), n in pairs.items():
            if n >= self.min_shared and a in G and b in G:
                G.add_edge(a, b, weight=n / (self.count[a] + self.count[b] - n))
        G.remove_nodes_from(list(nx.isolates(G)))

        keep = {
            frozenset((n, m))
            for n in G
            for m in sorted(G[n], key=lambda m: G[n][m]["weight"], reverse=True)[
                : self.top_links
            ]
        }
        G.remove_edges_from([e for e in G.edges if frozenset(e) not in keep])

        self.graph = G
        self.communities = nx.community.louvain_communities(G, weight="weight", seed=42)
        return G

    def top_edges(self, k: int = 5) -> list[Any]:
        """Return the top k edges by their weight

        Returns:
            list[Any]:
        """
        if self.graph is None:
            self.compute()
        top_k = sorted(
            self.graph.edges(data="weight", default=0),
            key=lambda e: e[2],
            reverse=True,
        )[:k]

        return top_k

    def plot(self, to_save: bool = False) -> None:
        """Plot the graph"""
        if self.graph is None:
            self.compute()
        G = self.graph
        group = {n: i for i, c in enumerate(self.communities) for n in c}
        pos = nx.spring_layout(G, weight=None, k=0.55, iterations=500, seed=7)

        fig, ax = plt.subplots(figsize=(20, 16))
        ax.margins(0.03)
        palette = plt.get_cmap("Set3")
        widths = [1 + 8 * d["weight"] for *_, d in G.edges(data=True)]
        nx.draw_networkx_edges(G, pos, ax=ax, width=widths, alpha=0.25)
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_size=[150 + 11 * self.count[n] for n in G],
            node_color=[palette(group[n] % 12) for n in G],
            edgecolors="#444",
            linewidths=0.8,
        )
        for n, (x, y) in pos.items():
            ax.text(
                x,
                y,
                n,
                ha="center",
                va="center",
                fontsize=9 + min(self.count[n], 150) / 25,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.55),
            )

        ax.set_title(
            f"Book Library Graph \n {self.n_books} books accross {len(self.count)} distinct tags"
        )
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=14,
                mec="#444",
                mfc=palette(i % 12),
                label=", ".join(sorted(c, key=lambda t: (-self.count[t], t))[:3]),
            )
            for i, c in enumerate(self.communities)
        ]
        handles += [
            Line2D(
                [], [], marker="o", ls="", ms=ms, mec="#444", mfc="none", label=label
            )
            for ms, label in (
                (7, "Small circle: fewer books"),
                (18, "Large circle: more books"),
            )
        ]
        handles.append(
            Line2D([], [], color="#bbb", lw=6, label="Thicker line: more similar tags")
        )
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            fontsize=12,
            labelspacing=1.1,
            borderpad=1,
        )
        ax.axis("off")
        fig.tight_layout()
        if to_save:
            fig.savefig(GRAPH_EXPORT_FOLDER / f"graph-{get_date()}.png", dpi=150)


if __name__ == "__main__":
    graph = GenerateGraph()
    G = graph.compute_graph()
    graph.plot_graph()
