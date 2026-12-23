# RoboPink: robot path planning (DAA project)

## Run
    pip install pygame matplotlib
    python simulator.py                  # interactive simulator
    python test_algorithms.py            # correctness check
    python experiments.py                # results/ CSV, summary and charts
    python simulator.py --screenshots    # regenerate the paper's figures

## Controls
SPACE run/pause | 1 Dijkstra, 2 A*, 3 D* Lite | B block the route ahead | R reset
N new map | C clear walls | T replan policy | E export CSV | up/down speed
Mouse: drag to draw or erase walls; pick Start or Goal and click to move it.

## Files
algorithms.py       Dijkstra, A*, D* Lite
simulator.py        Pygame interface
experiments.py      repeatable experiments and charts
test_algorithms.py  checks against breadth-first search
