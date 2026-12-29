"""Deterministic tabular tasks. Only the evaluator sees a World object."""
from dataclasses import dataclass
from collections import deque
from random import Random

# Each transition stores next state, reward, terminal flag.
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
LAKE4 = ("SFFF", "FHFH", "FFFH", "HFFG")
LAKE8 = ("SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
         "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG")
KEY = ("S...#....G", ".##.#.####", ".#..D....#", ".#.##.##.#",
       ".#..#..#..", "...##.###.", ".#K.#.....")
# Real steps per phase. The last three tasks have two equal-length phases.
BUDGET = dict(Lake4=500, Lake8=2000, Cliff=1800, Wind=2400, Taxi=16000,
              KeyDoor=2400, Maze=3000, Wall=6000, Open=3000, Close=3000, Shift=3000)


def goal(reward, done):
    """Across these tasks only falling in a hole terminates with zero."""
    return done and reward != 0


@dataclass
class World:
    table: list
    starts: tuple
    horizon: int

    def distances(self):
        # Oracle used ONLY after choosing actions, for scoring and tests.
        rev, d, queue = {}, {}, deque()
        for s, row in enumerate(self.table):
            for nxt, reward, done in row:
                if goal(reward, done) and s not in d:
                    d[s] = 1
                    queue.append(s)
                if not done:
                    rev.setdefault(nxt, []).append(s)
        while queue:
            s = queue.popleft()
            for p in rev.get(s, ()):
                if p not in d:
                    d[p] = d[s] + 1
                    queue.append(p)
        return {s: d[s] for s in self.starts}


def maze(seed):
    """Random depth-first spanning tree over 7 x 7 rooms."""
    rng = Random(90210 + seed)
    board = [['#'] * 13 for _ in range(13)]
    board[0][0] = 'S'
    stack = [(0, 0)]
    while stack:
        y, x = stack[-1]
        choices = [(y + 2*i, x + 2*j) for i, j in MOVES
                   if 0 <= y + 2*i < 13 and 0 <= x + 2*j < 13
                   and board[y + 2*i][x + 2*j] == '#']
        if not choices:
            stack.pop()
            continue
        r, c = rng.choice(choices)
        board[(y+r)//2][(x+c)//2] = board[r][c] = '.'
        stack.append((r, c))
    board[-1][-1] = 'G'
    return tuple(''.join(row) for row in board)


def grid(name, seed=0, opened=False):
    if name.startswith("Lake"):
        board = LAKE4 if name == "Lake4" else LAKE8
    elif name == "Cliff":
        board = ("."*12,)*3 + ("SCCCCCCCCCCG",)
    elif name == "Wind":
        board = ("."*10,)*3 + ("S......G..",) + ("."*10,)*3
    elif name == "Maze":
        board = maze(seed)
    elif name == "KeyDoor":
        board = KEY
    elif name in ("Open", "Close", "Wall", "Shift"):
        board = ("."*10,)*4 + ("S........G",) + ("."*10,)
    else:
        raise ValueError(name)
    h, w = len(board), len(board[0])
    n = h*w
    gate = 2 + seed % 4 if name == "Shift" else 4
    start = ''.join(board).index('S')
    actions = MOVES[::-1] if name.startswith('Lake') else MOVES
    # reversed order gives left, down, right, up
    table = []
    for s in range(n * (2 if name == 'KeyDoor' else 1)):
        y, x = divmod(s % n, w)
        row = []
        for dy, dx in actions:
            wind = (0, 0, 0, 1, 1, 1, 2, 2, 1, 0)[x] if name == "Wind" else 0
            r = max(0, min(h-1, y+dy-wind))
            c = max(0, min(w-1, x+dx))
            wall = (name in ("Open", "Close", "Wall", "Shift") and {x, c} == {4, 5}
                    and y != 0 and not (opened and y == gate))
            if wall or board[r][c] == '#' or (board[r][c] == 'D' and s < n):
                r, c = y, x
            tile = board[r][c]
            nxt = r*w+c + n*int(s >= n or tile == 'K')
            reward = -1 if name in ("Wind", "Cliff") else int(tile == 'G')
            if tile == 'C':
                nxt, reward = start, -100
            row.append((nxt, reward, tile in 'GH'))
        table.append(row)
    return World(table, (start,), 100 if name == "Lake4" else 200)


def taxi():
    stations = (0, 4, 20, 23)
    # columns with a barrier to the right, by row
    walls = ({1}, {1}, set(), {0, 2}, {0, 2})
    table, starts = [], []
    for s in range(500):
        pos, rem = divmod(s, 20)
        passenger, dest = divmod(rem, 4)
        y, x = divmod(pos, 5)
        if passenger < 4 and passenger != dest:
            starts.append(s)
        row = []
        for a in range(6):
            p, loc, reward, done = passenger, pos, -1, False
            if a == 0 and y < 4:
                loc += 5
            elif a == 1 and y > 0:
                loc -= 5
            elif a == 2 and x < 4 and x not in walls[y]:
                loc += 1
            elif a == 3 and x > 0 and x-1 not in walls[y]:
                loc -= 1
            elif a == 4:
                if p < 4 and stations[p] == pos:
                    p = 4
                else:
                    reward = -10
            elif a == 5:
                if p == 4 and pos == stations[dest]:
                    p, reward, done = dest, 20, True
                elif p == 4 and pos in stations:
                    p = stations.index(pos)
                else:
                    reward = -10
            row.append((loc*20 + p*4 + dest, reward, done))
        table.append(row)
    return World(table, tuple(starts), 200)


def phases(name, seed):
    if name == 'Taxi':
        return [taxi()]
    if name in ('Open', 'Close', 'Shift'):
        return [grid(name, seed, flag) for flag in (name == 'Close', name != 'Close')]
    return [grid(name, seed)]
