"""Repeatable experiments. Writes results/raw_results.csv, results/summary.txt and two charts."""
import csv, os, platform, random, statistics, sys, time, tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms import Grid, DStarLite, astar, dijkstra

SIZES, SEEDS, DENSITY, REPEATS = (20, 40, 80), 30, 0.20, 5
SCENARIOS = ("block_near_robot", "block_near_goal", "block_off_route", "remove_obstacle", "no_route")
FRESH = {"Dijkstra": dijkstra, "A*": astar}
OUT = "results"


def make_map(n, seed):
    """Random solvable map; the start is top-left and the goal bottom-right."""
    rng = random.Random(seed * 1000 + n)
    start, goal = 0, n * n - 1
    while True:
        blocked = {i for i in range(n * n) if rng.random() < DENSITY} - {start, goal}
        grid = Grid(n, n, blocked)
        path, _ = astar(grid, start, goal)
        if path:
            return grid, path, rng


def choose_change(kind, grid, path, pos, rng):
    """Cells to toggle. Every planner is given exactly the same cells."""
    ahead = path[path.index(pos) + 1:-1]
    if kind == "block_near_robot":
        return [ahead[min(2, len(ahead) - 1)]]
    if kind == "block_near_goal":
        return [ahead[max(0, len(ahead) - 3)]]
    if kind == "block_off_route":
        return [rng.choice([i for i in range(grid.w * grid.h)
                            if i not in grid.blocked and i not in path])]
    if kind == "remove_obstacle":   # an obstacle that touches the remaining route
        near = sorted({nb for c in ahead for nb in grid.adj[c] if nb in grid.blocked})
        return [rng.choice(near)]
    goal = path[-1]                 # no_route: wall the goal in
    return [nb for nb in grid.adj[goal] if nb not in grid.blocked and nb != pos]


def timed(fn):
    t = time.perf_counter()
    result = fn()
    return (time.perf_counter() - t) * 1000, result


def peak_kib(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024


def initial_rows(n, seed, grid, start, goal):
    for name in ("Dijkstra", "A*", "D* Lite"):
        def run():
            if name in FRESH:
                return FRESH[name](grid, start, goal)
            d = DStarLite(grid, start, goal)
            d.compute()
            return d.path(), d.expanded
        times = []
        for _ in range(REPEATS):
            ms, (path, order) = timed(run)
            times.append(ms)
        yield dict(size=n, seed=seed, scenario="initial", algorithm=name, path_length=len(path) - 1,
                   expanded=len(order), ms=round(statistics.median(times), 4),
                   peak_kib=round(peak_kib(run), 1), success=int(bool(path)))


def replan_rows(n, seed, kind, base, path, rng):
    start, goal = path[0], path[-1]
    pos = path[len(path) // 4]          # the robot has covered a quarter of the route
    cells = choose_change(kind, base, path, pos, rng)
    after = Grid(n, n, base.blocked ^ set(cells))
    before = Grid(n, n, base.blocked)
    first = DStarLite(before, start, goal)
    first.compute()
    kept = path[path.index(pos):]
    route_hit = bool(set(cells) & set(kept))
    optimal = len(astar(after, pos, goal)[0]) - 1     # -1 when no route exists

    for name in ("Dijkstra", "A*", "D* Lite"):
        times = []
        for _ in range(REPEATS):
            if name in FRESH:
                ms, (new_path, order) = timed(lambda: FRESH[name](after, pos, goal))
            else:
                planner = first.clone(Grid(n, n, after.blocked))
                def run():
                    planner.move_to(pos)
                    planner.cells_changed(cells)
                    planner.compute()
                    return planner.path(), planner.expanded
                ms, (new_path, order) = timed(run)
            times.append(ms)
        length = len(new_path) - 1
        assert length == optimal, (n, seed, kind, name, length, optimal)
        yield dict(size=n, seed=seed, scenario=kind, algorithm=name, path_length=length,
                   expanded=len(order), ms=round(statistics.median(times), 4), peak_kib="",
                   success=int(bool(new_path)), route_hit=int(route_hit),
                   kept_route_extra_steps=(len(kept) - 1 - optimal) if not route_hit else "")


def shortcut_test():
    """A wall with one far gap; a second gap then opens in the middle of the map."""
    out = []
    for n in SIZES:
        wall = {(n // 2) * n + c for c in range(n - 1)}       # only gap: far right
        start, goal = n // 4, (n - 1) * n + n // 4
        grid = Grid(n, n, wall)
        kept = len(astar(grid, start, goal)[0]) - 1
        grid.blocked.discard((n // 2) * n + n // 4)           # shortcut opens
        best = len(astar(grid, start, goal)[0]) - 1
        out.append(f"{n}x{n}: kept route {kept} steps, optimal {best} steps, penalty {kept - best}")
    return out


def charts(rows):
    colors = {"Dijkstra": "#7a1f3d", "A*": "#e0568a", "D* Lite": "#f5a9c4"}
    labels = ["First plan", "Block near\nrobot", "Block near\ngoal", "Block off\nroute", "Remove\nobstacle", "No route"]
    for key, ylabel, fname in (("expanded", "Median nodes expanded", "chart_expanded.png"),
                               ("ms", "Median time (ms)", "chart_time.png")):
        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
        for j, (name, col) in enumerate(colors.items()):
            vals = [statistics.median(r[key] for r in rows if r["size"] == 80 and r["algorithm"] == name
                                      and r["scenario"] == s) for s in ("initial",) + SCENARIOS]
            bars = ax.bar([i + (j - 1) * 0.27 for i in range(6)], vals, 0.27, label=name,
                          color=col, edgecolor="#4a0d25", linewidth=0.6)
            ax.bar_label(bars, fmt="%.0f" if key == "expanded" else "%.2g", fontsize=7, padding=2)
        ax.set_yscale("symlog", linthresh=1 if key == "expanded" else 0.01)
        ax.set_ylim(0, 30000 if key == "expanded" else 300)
        ax.set_xticks(range(6), labels)
        ax.set_ylabel(ylabel + ", log scale")
        ax.set_title(f"{ylabel} on 80 x 80 grids ({SEEDS} maps)")
        ax.legend(ncols=3, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname))
        plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for n in SIZES:
        for seed in range(SEEDS):
            grid, path, rng = make_map(n, seed)
            rows += initial_rows(n, seed, grid, path[0], path[-1])
            for kind in SCENARIOS:
                rows += replan_rows(n, seed, kind, grid, path, rng)
        print("done size", n, file=sys.stderr)
    fields = ["size", "seed", "scenario", "algorithm", "path_length", "expanded", "ms", "peak_kib",
              "success", "route_hit", "kept_route_extra_steps"]
    with open(os.path.join(OUT, "raw_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    charts(rows)

    lines = [f"Python {platform.python_version()} on {platform.system()} {platform.machine()}",
             "size scenario algorithm | median expanded | median ms | mean ms | peak KiB | success | path"]
    for n in SIZES:
        for s in ("initial",) + SCENARIOS:
            for a in ("Dijkstra", "A*", "D* Lite"):
                q = [r for r in rows if (r["size"], r["scenario"], r["algorithm"]) == (n, s, a)]
                mem = statistics.median(r["peak_kib"] for r in q) if s == "initial" else "-"
                lines.append(f"{n} {s} {a} | {statistics.median(r['expanded'] for r in q)} | "
                             f"{statistics.median(r['ms'] for r in q):.3f} | {statistics.mean(r['ms'] for r in q):.3f} | "
                             f"{mem} | {sum(r['success'] for r in q)}/{len(q)} | {statistics.median(r['path_length'] for r in q)}")
    lines.append("\nEvent-triggered policy (A* rows): kept route when change misses it")
    for n in SIZES:
        for s in SCENARIOS:
            q = [r for r in rows if r["size"] == n and r["scenario"] == s and r["algorithm"] == "A*" and not r["route_hit"]]
            if q:
                extra = [r["kept_route_extra_steps"] for r in q if r["path_length"] >= 0]
                lines.append(f"{n} {s}: skipped replans {len(q)}/{SEEDS}, suboptimal {sum(e > 0 for e in extra)}, "
                             f"max extra steps {max(extra, default=0)}, no-route {sum(r['path_length'] < 0 for r in q)}")
    lines += ["\nShortcut test (route not replanned because the change is off the route)"] + shortcut_test()
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
