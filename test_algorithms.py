"""Checks all three planners against breadth-first search on random changing maps."""
import random
from collections import deque
from algorithms import Grid, DStarLite, astar, dijkstra


def bfs(grid, s, t):
    if s in grid.blocked or t in grid.blocked:
        return None
    dist, q = {s: 0}, deque([s])
    while q:
        u = q.popleft()
        if u == t:
            return dist[u]
        for v in grid.adj[u]:
            if v not in dist and v not in grid.blocked:
                dist[v] = dist[u] + 1
                q.append(v)
    return None


def valid(grid, path, s, t):
    return (path[0] == s and path[-1] == t and not set(path) & grid.blocked
            and all(b in grid.adj[a] for a, b in zip(path, path[1:])))


def main(trials=600):
    checks = 0
    for seed in range(trials):
        rng = random.Random(seed)
        w, h = rng.randint(4, 18), rng.randint(4, 18)
        cells = range(w * h)
        start, goal = rng.sample(cells, 2)
        grid = Grid(w, h, {c for c in cells if rng.random() < 0.25} - {start, goal})
        d = DStarLite(grid, start, goal)
        d.compute()
        pos = start
        for _ in range(25):
            truth = bfs(grid, pos, goal)
            for path in (d.path(), astar(grid, pos, goal)[0], dijkstra(grid, pos, goal)[0]):
                if truth is None:
                    assert path == [], (seed, path)
                else:
                    assert len(path) - 1 == truth and valid(grid, path, pos, goal), (seed, truth, path)
                checks += 1
            path = d.path()
            if path and len(path) > 1 and rng.random() < 0.7:
                pos = path[1]
                d.move_to(pos)
            if pos == goal:
                break
            changed = []
            for _ in range(rng.randint(1, 4)):
                c = rng.choice(cells)
                if c not in (pos, goal):
                    grid.blocked ^= {c}
                    changed.append(c)
            d.cells_changed(changed)
            d.compute()
    print(f"PASS: {checks} path checks on {trials} random maps agree with breadth-first search")


if __name__ == "__main__":
    main()
