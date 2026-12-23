"""Pink robot path-planning simulator (Pygame).

Run:          python simulator.py
Screenshots:  python simulator.py --screenshots
"""
import csv, math, os, random, sys, time

if "--screenshots" in sys.argv:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from algorithms import Grid, DStarLite, astar, dijkstra

W, H = 15, 15                       # grid cells
BASE_CELL = 42                      # sizes below are for a 970 x 792 layout, then scaled
BASE_W, BASE_H = 20 + W * BASE_CELL + 320, 92 + H * BASE_CELL + 70

MAROON, PANEL, TILE = (61, 7, 30), (92, 16, 48), (255, 232, 240)
WALL, EXPLORED, ROUTE = (150, 36, 80), (247, 178, 205), (255, 79, 147)
PINK, HOT, WHITE, TRAIL = (255, 143, 184), (255, 45, 125), (255, 255, 255), (255, 205, 130)
MINT, GOLD = (140, 235, 200), (255, 200, 80)

ALGOS = ["Dijkstra", "A*", "D* Lite"]


class Sim:
    def __init__(self):
        if sys.platform == "win32":       # draw at real pixels: no blurry Windows stretching
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        pygame.init()
        if "--screenshots" in sys.argv:
            self.k = 1.25
        else:                             # fill the screen, leaving room for title bar and taskbar
            dw, dh = pygame.display.get_desktop_sizes()[0]
            self.k = min(dw * 0.95 / BASE_W, dh * 0.88 / BASE_H)
        self.cell, self.ox, self.oy = int(BASE_CELL * self.k), self.s(20), self.s(92)
        self.size = (self.ox + W * self.cell + self.s(320), self.oy + H * self.cell + self.s(70))
        pygame.display.set_caption("RoboPink: path planning simulator")
        self.screen = pygame.display.set_mode(self.size)
        self.font = pygame.font.Font(None, self.s(22))
        self.big = pygame.font.Font(None, self.s(40))
        self.mid = pygame.font.Font(None, self.s(26))
        self.algo = "D* Lite"
        self.event_triggered = True
        self.speed = 10
        self.start, self.goal = self.idx(1, 1), self.idx(H - 2, W - 2)
        self.history = []
        self.tool = "wall"
        self.buttons = []
        self.tick = 0
        self.random_map(7)

    def s(self, v):
        """Scale a layout size to screen pixels."""
        return max(1, round(v * self.k))

    def box(self, x, y, w, h):
        return pygame.Rect(self.s(x), self.s(y), self.s(w), self.s(h))

    @staticmethod
    def idx(r, c):
        return r * W + c

    def reset(self):
        """Robot back to start; keep the map."""
        self.pos = self.start
        self.path, self.order, self.shown = [], [], 0
        self.trail = [self.start]
        self.planner = None
        self.running = False
        self.progress = 0.0
        self.stats = dict(length="-", expanded="-", ms="-", replan="-", replans=0, skipped=0)
        self.status = "Ready. Press SPACE to plan and drive."

    def random_map(self, seed=None):
        rng = random.Random(seed)
        while True:
            blocked = {i for i in range(W * H) if rng.random() < 0.22} - {self.start, self.goal}
            self.grid = Grid(W, H, blocked)
            if astar(self.grid, self.start, self.goal)[0]:
                break
        self.reset()

    # ---------------- planning ----------------
    def plan(self, changed=None):
        t = time.perf_counter()
        if self.algo == "D* Lite":
            if self.planner is None:
                self.planner = DStarLite(self.grid, self.pos, self.goal)
            else:
                self.planner.move_to(self.pos)
                if changed:
                    self.planner.cells_changed(changed)
            self.planner.compute()
            path, order = self.planner.path(), list(self.planner.expanded)
        else:
            fn = astar if self.algo == "A*" else dijkstra
            path, order = fn(self.grid, self.pos, self.goal)
        ms = (time.perf_counter() - t) * 1000
        self.path, self.order, self.shown = path, order, 0
        length = len(path) - 1 if path else "no route"
        self.stats.update(length=length, expanded=len(order))
        self.stats["replan" if changed else "ms"] = f"{ms:.3f} ms"
        self.history.append(dict(algorithm=self.algo, event="replan" if changed else "initial",
                                 path_length=length, expanded=len(order), ms=round(ms, 4),
                                 success=int(bool(path))))
        return path

    def toggle_wall(self, cell, value=None):
        if cell in (self.start, self.goal, self.pos):
            return
        value = cell not in self.grid.blocked if value is None else value
        if value == (cell in self.grid.blocked):
            return
        self.grid.blocked.add(cell) if value else self.grid.blocked.discard(cell)
        if self.planner is None and not self.path:
            return
        ahead = self.path[self.path.index(self.pos):] if self.pos in self.path else []
        if not self.event_triggered or cell in ahead or not ahead:
            self.stats["replans"] += 1
            ok = self.plan(changed=[cell])
            self.running = self.running and bool(ok)
            self.status = "Map changed: route replanned." if ok else "No route. Remove an obstacle."
        else:
            self.stats["skipped"] += 1
            self.status = "Change is off the route: keeping the current path."
            if self.planner:                      # D* Lite must still record the change
                self.planner.move_to(self.pos)
                self.planner.cells_changed([cell])

    def block_ahead(self):
        if self.pos not in self.path:
            self.status = "Start driving first, then press B."
            return
        ahead = self.path[self.path.index(self.pos) + 1:-1]
        if ahead:
            self.toggle_wall(ahead[min(3, len(ahead) - 1)], True)

    def go(self):
        if self.pos == self.goal:
            self.reset()
        if not self.path:
            self.plan()
        self.running = bool(self.path)
        self.status = "Driving to the goal..." if self.running else "No route. Remove an obstacle."

    def step(self):
        if self.pos != self.goal and self.pos in self.path:
            self.pos = self.path[self.path.index(self.pos) + 1]
            self.trail.append(self.pos)
            self.stats["length"] = len(self.path) - 1 - self.path.index(self.pos)
        if self.pos == self.goal:
            self.running = False
            self.status = "Goal reached! Press R to reset."

    def export(self):
        with open("sim_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["algorithm", "event", "path_length", "expanded", "ms", "success"])
            w.writeheader()
            w.writerows(self.history)
        self.status = f"Saved {len(self.history)} rows to sim_results.csv"

    def set_algo(self, name):
        self.algo = name
        self.reset()
        self.status = f"{name} selected. Press SPACE."

    def set_tool(self, tool):
        self.tool = tool
        self.status = "Click a cell to place the " + tool + "." if tool != "wall" else "Drag to draw or erase walls."

    def toggle_policy(self):
        self.event_triggered = not self.event_triggered

    # ---------------- drawing ----------------
    def rect(self, cell, shrink=1):
        r, c = divmod(cell, W)
        g, n = self.s(shrink), self.cell
        return pygame.Rect(self.ox + c * n + g, self.oy + r * n + g, n - 2 * g, n - 2 * g)

    def text(self, value, x, y, color=WHITE, font=None):
        self.screen.blit((font or self.font).render(str(value), True, color), (self.s(x), self.s(y)))

    def button(self, label, x, y, w, action, active=False):
        r = self.box(x, y, w, 30)
        hover = r.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(self.screen, HOT if active else (168, 50, 98) if hover else (128, 30, 70), r,
                         border_radius=self.s(15))
        pygame.draw.rect(self.screen, PINK, r, 1, border_radius=self.s(15))
        img = self.font.render(label, True, WHITE)
        self.screen.blit(img, img.get_rect(center=r.center))
        self.buttons.append((r, action))

    def robot(self, cx, cy, s):
        cy += math.sin(self.tick / 8) * s * .08
        line = max(2, round(s * .14))
        pygame.draw.line(self.screen, MAROON, (cx, cy - s * .7), (cx, cy - s), line)
        pygame.draw.circle(self.screen, GOLD, (cx, cy - s), max(3, s * .18))
        for dx in (-1, 1):
            pygame.draw.circle(self.screen, HOT, (cx + dx * s * .75, cy), s * .22)
        head = pygame.Rect(0, 0, s * 1.5, s * 1.3)
        head.center = (cx, cy)
        pygame.draw.rect(self.screen, PINK, head, border_radius=int(s * .45))
        pygame.draw.rect(self.screen, MAROON, head, line, border_radius=int(s * .45))
        face = head.inflate(-s * .35, -s * .55)
        pygame.draw.rect(self.screen, MAROON, face, border_radius=int(s * .25))
        for dx in (-1, 1):
            pygame.draw.circle(self.screen, MINT, (cx + dx * s * .27, cy), max(2, s * .13))

    def draw(self):
        k = self.s
        self.screen.fill(MAROON)
        self.buttons = []
        self.text("RoboPink", 20, 16, PINK, self.big)
        self.text("Optimal path planning for an autonomous robot in a dynamic grid", 20, 52, TILE, self.mid)

        explored = set(self.order[:int(self.shown)])
        for i in range(W * H):
            color = WALL if i in self.grid.blocked else EXPLORED if i in explored else TILE
            pygame.draw.rect(self.screen, color, self.rect(i), border_radius=k(7))
            if i in self.grid.blocked:
                pygame.draw.rect(self.screen, PINK, self.rect(i, 9), k(2), border_radius=k(5))
        for c in self.trail:
            pygame.draw.circle(self.screen, TRAIL, self.rect(c).center, k(8))
        if self.path and self.shown >= len(self.order) and self.pos in self.path:
            pts = [self.rect(c).center for c in self.path[self.path.index(self.pos):]]
            if len(pts) > 1:
                pygame.draw.lines(self.screen, ROUTE, False, pts, k(8))
        g = self.rect(self.goal).center
        pulse = self.cell * (.43 + math.sin(self.tick / 6) * .05)
        star = [(g[0] + math.cos(a * math.pi / 5 - math.pi / 2) * (pulse if a % 2 == 0 else pulse * .45),
                 g[1] + math.sin(a * math.pi / 5 - math.pi / 2) * (pulse if a % 2 == 0 else pulse * .45))
                for a in range(10)]
        pygame.draw.polygon(self.screen, GOLD, star)
        pygame.draw.polygon(self.screen, MAROON, star, k(2))
        pygame.draw.rect(self.screen, HOT, self.rect(self.start, 3), k(4), border_radius=k(8))
        self.robot(*self.rect(self.pos).center, self.cell * .56)

        x = 20 + (self.size[0] - self.ox - k(320)) / self.k + 20     # side panel, layout units
        pygame.draw.rect(self.screen, PANEL, self.box(x - 8, 12, 300, self.size[1] / self.k - 24),
                         border_radius=k(18))
        self.text("Algorithm  (keys 1, 2, 3)", x, 24, PINK)
        for n, name in enumerate(ALGOS):
            self.button(name, x + n * 95, 44, 89, lambda name=name: self.set_algo(name), self.algo == name)
        self.button("Pause (space)" if self.running else "Run (space)", x, 86, 138,
                    lambda: setattr(self, "running", False) if self.running else self.go(), self.running)
        self.button("Reset (R)", x + 146, 86, 138, self.reset)
        self.button("Block ahead (B)", x, 122, 138, self.block_ahead)
        self.button("New map (N)", x + 146, 122, 138, self.random_map)
        self.button("Clear walls (C)", x, 158, 138, lambda: (self.grid.blocked.clear(), self.reset()))
        self.button("Export CSV (E)", x + 146, 158, 138, self.export)
        for n, tool in enumerate(("wall", "start", "goal")):
            self.button(tool.title(), x + n * 95, 194, 89, lambda t=tool: self.set_tool(t), self.tool == tool)
        self.button("Replan: only if route hit (T)" if self.event_triggered else "Replan: on every change (T)",
                    x, 230, 284, self.toggle_policy)

        self.text("Results", x, 278, PINK, self.mid)
        rows = [("Path length (steps left)", "length"), ("Nodes expanded (last)", "expanded"),
                ("First planning time", "ms"), ("Last replanning time", "replan"),
                ("Replans", "replans"), ("Replans skipped", "skipped")]
        for n, (label, key) in enumerate(rows):
            y = 306 + n * 30
            pygame.draw.rect(self.screen, MAROON, self.box(x, y - 5, 284, 26), border_radius=k(8))
            self.text(label, x + 10, y + 1, TILE)
            self.text(self.stats[key], x + 190, y + 1, MINT)

        self.text("Legend", x, 500, PINK, self.mid)
        legend = [(TILE, "Free cell"), (WALL, "Obstacle"), (EXPLORED, "Explored"),
                  (ROUTE, "Planned route"), (TRAIL, "Robot trail"), (GOLD, "Goal star")]
        for n, (color, label) in enumerate(legend):
            lx, ly = x + (n % 2) * 145, 530 + (n // 2) * 26
            pygame.draw.rect(self.screen, color, self.box(lx, ly, 16, 16), border_radius=k(4))
            self.text(label, lx + 24, ly + 1)
        self.text("Speed: up / down arrows", x, 620, TILE)
        self.text("Drag on the grid to draw or erase", x, 642, TILE)

        y = (self.oy + H * self.cell) / self.k + 14
        width = W * self.cell / self.k
        pygame.draw.rect(self.screen, PANEL, self.box(20, y, width, 40), border_radius=k(14))
        self.text(f"[{self.algo}]  {self.status}", 34, y + 11, WHITE, self.mid)

    # ---------------- loop ----------------
    def cell_at(self, pos):
        c, r = (pos[0] - self.ox) // self.cell, (pos[1] - self.oy) // self.cell
        return self.idx(r, c) if 0 <= r < H and 0 <= c < W else None

    def run(self):
        clock = pygame.time.Clock()
        paint = None
        keys = {pygame.K_1: lambda: self.set_algo("Dijkstra"), pygame.K_2: lambda: self.set_algo("A*"),
                pygame.K_3: lambda: self.set_algo("D* Lite"), pygame.K_r: self.reset,
                pygame.K_n: self.random_map, pygame.K_b: self.block_ahead, pygame.K_e: self.export,
                pygame.K_t: self.toggle_policy,
                pygame.K_c: lambda: (self.grid.blocked.clear(), self.reset())}
        while True:
            dt = clock.tick(60) / 1000
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return pygame.quit()
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_SPACE:
                        if self.running:
                            self.running = False
                        else:
                            self.go()
                    elif e.key == pygame.K_UP:
                        self.speed = min(40, self.speed + 2)
                    elif e.key == pygame.K_DOWN:
                        self.speed = max(2, self.speed - 2)
                    elif e.key in keys:
                        keys[e.key]()
                if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    for r, action in self.buttons:
                        if r.collidepoint(e.pos):
                            action()
                            break
                    else:
                        cell = self.cell_at(e.pos)
                        if cell is None:
                            continue
                        if self.tool == "wall":
                            paint = cell not in self.grid.blocked
                            self.toggle_wall(cell, paint)
                        elif cell != (self.goal if self.tool == "start" else self.start):
                            self.grid.blocked.discard(cell)
                            setattr(self, self.tool, cell)
                            self.reset()
                if e.type == pygame.MOUSEBUTTONUP:
                    paint = None
                if e.type == pygame.MOUSEMOTION and paint is not None:
                    cell = self.cell_at(e.pos)
                    if cell is not None:
                        self.toggle_wall(cell, paint)
            self.tick += 1
            if self.shown < len(self.order):
                self.shown += max(2, len(self.order) / 60)
            elif self.running:
                self.progress += dt * self.speed
                while self.progress >= 1 and self.running:
                    self.progress -= 1
                    self.step()
            self.draw()
            pygame.display.flip()


def screenshots():
    """Drive the real simulator through fixed scenes and save what it draws."""
    os.makedirs("screenshots", exist_ok=True)
    sim = Sim()

    def snap(name):
        sim.shown = len(sim.order)
        sim.draw()
        pygame.image.save(sim.screen, f"screenshots/{name}.png")
        print(name, sim.stats)

    def drive(steps):
        for _ in range(steps):
            sim.step()

    snap("fig1_start")
    for k, name in enumerate(ALGOS):
        sim.set_algo(name)
        sim.go()
        snap(f"fig{k + 2}_{['dijkstra', 'astar', 'dstar'][k]}")
    drive(8)
    sim.block_ahead()
    sim.status = "New obstacle on the route: D* Lite replanned."
    snap("fig5_replan")
    drive(500)
    snap("fig6_goal")
    sim.reset()
    sim.go()
    drive(8)
    for cell in list(sim.grid.adj[sim.goal]):
        sim.toggle_wall(cell, True)
    snap("fig7_no_route")


if __name__ == "__main__":
    screenshots() if "--screenshots" in sys.argv else Sim().run()
