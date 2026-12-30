from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from src.constants import DATA_DIR
from src.constants import GRAPH_EXPORT_DIR
from src.helpers import get_date, do_split


class PauseAtEndWriter(PillowWriter):
    """PillowWriter that keeps the last GIF frame on screen longer."""

    def __init__(self, fps, pause_ms):
        super().__init__(fps=fps)
        self.pause_ms = pause_ms

    def finish(self):
        durations = [int(1000 / self.fps)] * len(self._frames)
        durations[-1] = self.pause_ms
        self._frames[0].save(
            self.outfile,
            save_all=True,
            append_images=self._frames[1:],
            duration=durations,
            loop=0,
        )


class EvolvingGraph:
    def __init__(
        self,
        path,
        min_books: int = 8,
        min_shared: int = 4,
        top_links: int = 2,
        exclude_wishlisted: bool = True,
        cols: str = "tags_extend",
        relax: float = 0.01,
        new_frames: int = 8,
    ) -> None:
        self.path = path
        self.min_books = min_books
        self.min_shared = min_shared
        self.top_links = top_links
        self.exclude_wishlisted = exclude_wishlisted
        self.cols = cols
        self.relax = relax
        self.new_frames = new_frames
        self.snapshots = []

    def load(self) -> pd.DataFrame:
        """Read books that have a finish date, oldest first."""
        df = pd.read_parquet(self.path)
        if self.exclude_wishlisted:
            df = df[df["Wish List"] == 0]
        df = df[df["Status"] == "Read"]
        df = df.assign(finished=pd.to_datetime(df["Date Finished"], errors="coerce"))
        undated = df["finished"].isna().sum()
        if undated:
            print(f"Skipped {undated} read books without a finish date")
        df = df.dropna(subset=["finished"])
        return df.sort_values("finished", kind="stable")

    def build_graph(self, count: Counter, pairs: Counter) -> nx.Graph:
        G = nx.Graph()
        G.add_nodes_from(sorted(t for t, n in count.items() if n >= self.min_books))
        for (a, b), n in sorted(pairs.items()):
            if n >= self.min_shared and a in G and b in G:
                G.add_edge(a, b, weight=n / (count[a] + count[b] - n))
        G.remove_nodes_from(list(nx.isolates(G)))
        keep = {
            frozenset((n, m))
            for n in G
            for m in sorted(G[n], key=lambda m: G[n][m]["weight"], reverse=True)[
                : self.top_links
            ]
        }
        G.remove_edges_from([e for e in G.edges if frozenset(e) not in keep])
        return G

    def compute(self) -> list:
        """Precompute one cumulative snapshot (graph, colours, layout) per book."""
        df = self.load()
        count, pairs = Counter(), Counter()
        colors, next_color = {}, 0
        first_seen = {}
        self.snapshots = []

        for n_books, (_, book) in enumerate(df.iterrows(), start=1):
            value = book[self.cols]
            tags = sorted(set(do_split(value if pd.notna(value) else "")))
            count.update(tags)
            pairs.update(combinations(tags, 2))

            G = self.build_graph(count, pairs)
            if not G:
                continue

            used = set()
            communities = nx.community.louvain_communities(G, weight="weight", seed=42)
            for community in sorted(communities, key=lambda c: (-len(c), min(c))):
                previous = Counter(colors[t] for t in sorted(community) if t in colors)
                color = next(
                    (c for c, _ in previous.most_common() if c not in used), None
                )
                if color is None:
                    color, next_color = next_color, next_color + 1
                used.add(color)
                colors.update(dict.fromkeys(community, color))

            frame = len(self.snapshots)
            for t in G:
                first_seen.setdefault(t, frame)

            self.snapshots.append(
                {
                    "label": f"{book['finished']:%b %Y}",
                    "title": book.get("Title", ""),
                    "graph": G,
                    "count": count.copy(),
                    "colors": {t: colors[t] for t in G},
                    "new": {t for t in G if frame - first_seen[t] < self.new_frames},
                    "n_books": n_books,
                }
            )

        self.compute_layouts()
        return self.snapshots

    @staticmethod
    def community_layout(G: nx.Graph, colors: dict, gap: float = 0.05) -> dict:
        """One cluster per community (colour), with linked clusters kept close."""
        groups = {}
        for n in G:
            groups.setdefault(colors[n], []).append(n)

        meta = nx.Graph()
        meta.add_nodes_from(groups)
        for a, b, d in G.edges(data=True):
            u, v = colors[a], colors[b]
            if u != v:
                old = meta.get_edge_data(u, v, {"weight": 0})["weight"]
                meta.add_edge(u, v, weight=old + d["weight"])

        keys = list(groups)
        start = nx.spring_layout(meta, weight="weight", seed=7)
        centres = np.array([start[c] for c in keys], dtype=float)
        radii = np.array([0.16 * np.sqrt(len(groups[c])) for c in keys])

        # Pull all clusters inwards, then push apart the ones that overlap
        for _ in range(500):
            centres *= 0.99
            for i, j in combinations(range(len(keys)), 2):
                delta = centres[j] - centres[i]
                dist = np.linalg.norm(delta) + 1e-9
                overlap = radii[i] + radii[j] + gap - dist
                if overlap > 0:
                    shift = delta / dist * overlap / 2
                    centres[i] -= shift
                    centres[j] += shift

        pos = {}
        for key, centre, radius in zip(keys, centres, radii):
            local = nx.spring_layout(
                G.subgraph(groups[key]), weight=None, iterations=200, seed=7
            )
            local = nx.rescale_layout_dict(local, scale=radius)
            pos.update({n: centre + xy for n, xy in local.items()})
        return nx.rescale_layout_dict(pos, scale=1)

    def compute_layouts(self) -> None:
        """Lay out the last graph first, then work backwards to the first one."""
        if not self.snapshots:
            return
        params = dict(weight=None, k=0.55, seed=7)
        last = self.snapshots[-1]
        last["pos"] = self.community_layout(last["graph"], last["colors"])
        known = dict(last["pos"])

        for s in reversed(self.snapshots[:-1]):
            G = s["graph"]
            missing = [n for n in G if n not in known]
            if missing:
                extra = nx.spring_layout(G, iterations=50, **params)
                known.update({n: extra[n] for n in missing})
            start = {n: known[n] for n in G}
            target = nx.spring_layout(G, pos=start, iterations=30, **params)
            s["pos"] = {
                n: (1 - self.relax) * start[n] + self.relax * target[n] for n in G
            }
            known.update(s["pos"])

    def animate(
        self,
        to_save: bool = False,
        interval: int = 150,
        pause: int = 10_000,
        dpi: int = 70,
        step: int = 5,
    ) -> FuncAnimation:
        if not self.snapshots:
            self.compute()
        if not self.snapshots:
            raise ValueError("No graph to show: lower min_books or min_shared")

        palette = plt.get_cmap("Set3")
        fig, ax = plt.subplots(figsize=(16, 12))
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)

        def draw(i):
            s = self.snapshots[i]
            G, pos, count = s["graph"], s["pos"], s["count"]
            ax.clear()
            nx.draw_networkx_edges(
                G,
                pos,
                ax=ax,
                alpha=0.25,
                width=[1 + 8 * d["weight"] for *_, d in G.edges(data=True)],
            )
            nx.draw_networkx_nodes(
                G,
                pos,
                ax=ax,
                node_size=[150 + 11 * count[n] for n in G],
                node_color=[palette(s["colors"][n] % 12) for n in G],
                edgecolors=["red" if n in s["new"] else "#444" for n in G],
                linewidths=[2.5 if n in s["new"] else 0.8 for n in G],
            )
            for n in G:
                ax.text(
                    *pos[n],
                    n,
                    ha="center",
                    va="center",
                    fontsize=9 + min(count[n], 150) / 25,
                    bbox=dict(
                        boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.55
                    ),
                )
            # Fit the view to the current frame
            xs, ys = zip(*pos.values())
            ax.set_xlim(min(xs) - 0.08, max(xs) + 0.08)
            ax.set_ylim(min(ys) - 0.08, max(ys) + 0.08)
            ax.set_title(
                f"Book Library Graph, {s['label']}\n"
                f"{s['n_books']} books read, {len(count)} distinct tags\n"
                f"{s['title']}",
                fontsize=16,
                parse_math=False,
            )
            ax.axis("off")

        n = len(self.snapshots)
        frames = list(range(0, n - 1, step)) + [n - 1]
        anim = FuncAnimation(
            fig, draw, frames=frames, interval=interval, repeat_delay=pause
        )
        if to_save:
            out = GRAPH_EXPORT_DIR / f"{self.cols}-evolving-{get_date()}.gif"
            writer = PauseAtEndWriter(fps=1000 / interval, pause_ms=pause)
            anim.save(out, writer=writer, dpi=dpi)
            print(f"Saved {out}")
        return anim


if __name__ == "__main__":
    graph = EvolvingGraph(DATA_DIR / "02_tagged.parquet")
    anim = graph.animate(to_save=True, interval=2, dpi=75, step=10)
    plt.show()
