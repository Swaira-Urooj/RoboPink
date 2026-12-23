"""Dijkstra, A* and D* Lite on a 4-connected grid with unit step cost."""
import heapq

INF = float("inf")


class Grid:
    def __init__(self, width, height, blocked=()):
        self.w, self.h = width, height
        self.blocked = set(blocked)
        self.adj = []
        for i in range(width * height):
            r, c = divmod(i, width)
            n = []
            if r > 0: n.append(i - width)
            if c < width - 1: n.append(i + 1)
            if r < height - 1: n.append(i + width)
            if c > 0: n.append(i - 1)
            self.adj.append(n)

    def free(self, i):
        return i not in self.blocked

    def manhattan(self, a, b):
        ar, ac = divmod(a, self.w)
        br, bc = divmod(b, self.w)
        return abs(ar - br) + abs(ac - bc)


def best_first(grid, start, goal, use_heuristic):
    """Returns (path, expanded_cells_in_order). path is [] if there is no route."""
    if start in grid.blocked or goal in grid.blocked:
        return [], []
    h = (lambda n: grid.manhattan(n, goal)) if use_heuristic else (lambda n: 0)
    g = {start: 0}
    parent = {start: None}
    heap = [(h(start), h(start), start)]
    closed, order = set(), []
    while heap:
        _, _, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        order.append(node)
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], order
        for nb in grid.adj[node]:
            if nb in grid.blocked or nb in closed:
                continue
            cost = g[node] + 1
            if cost < g.get(nb, INF):
                g[nb] = cost
                parent[nb] = node
                hn = h(nb)
                heapq.heappush(heap, (cost + hn, hn, nb))
    return [], order


def dijkstra(grid, start, goal):
    return best_first(grid, start, goal, False)


def astar(grid, start, goal):
    return best_first(grid, start, goal, True)


class DStarLite:
    """D* Lite (Koenig & Likhachev, 2002), searching backwards from the goal.

    The priority queue uses lazy deletion: self.open holds the live key of each
    queued cell and outdated heap entries are skipped when popped.
    """

    def __init__(self, grid, start, goal):
        self.grid, self.start, self.goal = grid, start, goal
        self.last = start
        self.km = 0
        self.g, self.rhs = {}, {goal: 0}
        self.open, self.heap = {}, []
        self.expanded = []
        self._push(goal, self._key(goal))

    def clone(self, grid):
        c = object.__new__(DStarLite)
        c.__dict__.update(self.__dict__)
        c.grid = grid
        c.g, c.rhs, c.open = dict(self.g), dict(self.rhs), dict(self.open)
        c.heap, c.expanded = list(self.heap), []
        return c

    def _key(self, s):
        m = min(self.g.get(s, INF), self.rhs.get(s, INF))
        return (m + self.grid.manhattan(self.start, s) + self.km, m)

    def _push(self, s, key):
        self.open[s] = key
        heapq.heappush(self.heap, (key, s))

    def _cost(self, a, b):
        blocked = self.grid.blocked
        return INF if a in blocked or b in blocked else 1

    def _update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min((self._cost(u, s) + self.g.get(s, INF)
                               for s in self.grid.adj[u]), default=INF)
        if self.g.get(u, INF) != self.rhs.get(u, INF):
            key = self._key(u)
            if self.open.get(u) != key:
                self._push(u, key)
        else:
            self.open.pop(u, None)

    def compute(self):
        self.expanded = []
        while self.heap:
            key, u = self.heap[0]
            if self.open.get(u) != key:          # outdated entry
                heapq.heappop(self.heap)
                continue
            s = self.start
            if not (key < self._key(s) or self.rhs.get(s, INF) != self.g.get(s, INF)):
                break
            heapq.heappop(self.heap)
            new_key = self._key(u)
            if key < new_key:                    # key is stale after robot motion
                self._push(u, new_key)
                continue
            del self.open[u]
            self.expanded.append(u)
            if self.g.get(u, INF) > self.rhs.get(u, INF):
                self.g[u] = self.rhs[u]
                for p in self.grid.adj[u]:
                    self._update_vertex(p)
            else:
                self.g[u] = INF
                for p in self.grid.adj[u] + [u]:
                    self._update_vertex(p)

    def move_to(self, cell):
        self.start = cell

    def cells_changed(self, cells):
        """Call after grid.blocked has been edited for these cells."""
        self.km += self.grid.manhattan(self.last, self.start)
        self.last = self.start
        for c in cells:
            self._update_vertex(c)
            for nb in self.grid.adj[c]:
                self._update_vertex(nb)

    def path(self):
        s = self.start
        if s in self.grid.blocked or self.rhs.get(s, INF) == INF:
            return []
        path, seen = [s], {s}
        while s != self.goal:
            s = min(self.grid.adj[s], key=lambda n: self._cost(s, n) + self.g.get(n, INF))
            if s in seen or s in self.grid.blocked:
                return []
            seen.add(s)
            path.append(s)
        return path
