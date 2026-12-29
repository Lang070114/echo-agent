"""Online agents. No transition table, task name, change flag or oracle."""
from collections import deque
from heapq import heappop, heappush
from math import sqrt
from random import Random

BASE = ('Random', 'SARSA', 'Q', 'Dyna', 'Dyna+', 'Dyna+Low', 'PS')
METHODS = BASE + ('Local', 'NoCheck', 'OnPath', 'ECHO')


class TD:
    """Random, SARSA, Q-learning, Dyna-Q and Dyna-Q+."""
    def __init__(self, mode, actions, seed, plans=20):
        self.mode, self.k, self.plans = mode, actions, plans
        self.rng = Random(seed)
        self.q, self.model, self.states = {}, {}, []
        self.pred, self.heap, self.priorities = {}, [], {}
        self.t = 0

    def begin(self):
        self.pending = None

    def choose(self, s, rng, epsilon):
        if self.mode == 'Random' or s not in self.q or rng.random() < epsilon:
            return rng.randrange(self.k)
        row = self.q[s]
        best = max(row)
        return rng.choice([i for i, value in enumerate(row) if value == best])

    def act(self, s):
        if self.pending is not None:
            a, self.pending = self.pending, None
            return a
        return self.choose(s, self.rng, 0.02 if self.mode == 'Dyna+Low' else 0.1)

    def predict(self, s, rng):
        return self.choose(s, rng, 0)

    def backup(self, s, a, r, z, done, follow=None):
        future = 0 if done else (max(self.q[z]) if follow is None else self.q[z][follow])
        self.q[s][a] += 0.5 * (r + 0.95 * future - self.q[s][a])

    def push(self, s, a):
        z, r, end = self.model[s][a]
        priority = abs(r + (0 if end else 0.95*max(self.q[z])) - self.q[s][a])
        if priority > self.priorities.get((s, a), 1e-5):
            self.priorities[s, a] = priority
            heappush(self.heap, (-priority, s, a))

    def sweep(self, s, a, z, r, done):
        row = self.model.setdefault(s, {})
        if a in row:
            self.pred[row[a][0]].discard((s, a))
        row[a] = z, r, done
        self.pred.setdefault(z, set()).add((s, a))
        self.push(s, a)
        n = 0
        while self.heap and n < self.plans:
            neg, x, b = heappop(self.heap)
            if self.priorities.get((x, b)) != -neg:
                continue
            del self.priorities[x, b]
            y, reward, end = self.model[x][b]
            self.backup(x, b, reward, y, end)
            for p, c in self.pred.get(x, ()):
                self.push(p, c)
            n += 1

    def learn(self, s, a, z, r, done):
        self.t += 1
        if self.mode == 'Random':
            return
        for state in (s, z):
            if state not in self.q:
                self.q[state] = [0.] * self.k
        if self.mode == 'PS':
            self.sweep(s, a, z, r, done)
            return
        if self.mode == 'SARSA' and not done:
            self.pending = self.choose(z, self.rng, 0.1)
        self.backup(s, a, r, z, done, self.pending)
        if self.mode not in ('Dyna', 'Dyna+', 'Dyna+Low'):
            return
        plus = self.mode != 'Dyna'
        if s not in self.model:
            self.states.append(s)
            # Untried actions in Dyna-Q+ initially predict neutral self-loops.
            self.model[s] = ({b: (s, 0, False, 0) for b in range(self.k)}
                             if plus else {})
        self.model[s][a] = z, r, done, self.t
        for _ in range(self.plans):
            x = self.rng.choice(self.states)
            row = self.model[x]
            b = self.rng.randrange(self.k) if plus else self.rng.choice(tuple(row))
            y, reward, end, last = row[b]
            if plus:
                reward += 0.001 * sqrt(self.t - last)
            self.backup(x, b, reward, y, end)


class Echo:
    """Experience graph with self-revising routes and timed retests."""
    def __init__(self, mode, actions, seed):
        self.rng, self.k = Random(seed), actions
        self.check = mode != 'NoCheck'
        self.on_path = mode == 'OnPath'
        self.route = mode != 'Local'
        self.graph, self.blocked = {}, {}
        self.policy = {}
        self.dirty = False
        self.t = self.episodes = self.probes = self.conflicts = 0
        self.next_check = 0
        self.events = []
        self.hypotheses = None
        self.at_start = True

    def begin(self):
        self.episodes += 1
        self.at_start = True
        self.plan = deque()
        self.seek = self.episodes % 4 == 0

    def compile(self):
        """Multi-source reverse BFS. A policy entry stores (action, length)."""
        if not self.dirty:
            return
        policy, rev, queue = {}, {}, deque()
        for x, row in self.graph.items():
            for b, (y, reward, end) in row.items():
                if end:
                    if reward != 0 and x not in policy:
                        policy[x] = (b, 1)
                        queue.append(x)
                elif y != x:
                    rev.setdefault(y, []).append((x, b))
        while queue:
            y = queue.popleft()
            for x, b in rev.get(y, ()):
                if x not in policy:
                    policy[x] = (b, policy[y][1]+1)
                    queue.append(x)
        self.policy, self.dirty = policy, False

    def frontier(self, s):
        """Walk to a nearest state with an untried action, then try one."""
        parents, queue = {s: None}, deque([s])
        while queue:
            x = queue.popleft()
            row = self.graph.get(x, {})
            if len(row) < self.k:
                untried = [b for b in range(self.k) if b not in row]
                self.plan.append(self.rng.choice(untried))
                while x != s:
                    x, b = parents[x]
                    self.plan.appendleft(b)
                return
            if self.route:
                for b, (y, _, end) in row.items():
                    if not end and y not in parents:
                        parents[y] = (x, b)
                        queue.append(y)

    def bridges(self):
        """Transport reversible edges along parallel observed transitions.

        A transported edge is only a hypothesis. It never enters the policy
        until the agent actually walks to its source and verifies it.
        """
        if self.hypotheses is not None:
            return self.hypotheses
        moves = {x: {b: y for b, (y, _, end) in row.items()
                     if x != y and not end} for x, row in self.graph.items()}
        seen, queue = set(), deque()
        for x, row in moves.items():
            for a, y in row.items():
                for back, dest in moves.get(y, {}).items():
                    if dest == x and a != back:
                        queue.append((x, y, a, back))
        result = set()
        while queue:
            x, y, a, back = queue.popleft()
            key = x, y, a, back
            if key in seen:
                continue
            seen.add(key)
            if a in self.blocked.get(x, {}) and back in self.blocked.get(y, {}):
                result.add((x, a, y))
            for b, u in moves.get(x, {}).items():
                v = moves.get(y, {}).get(b)
                if v is None or u == v or b in (a, back):
                    continue
                # Preserve aligned pairs only when both moves can be undone.
                if any(w == x and moves.get(v, {}).get(c) == y
                       for c, w in moves.get(u, {}).items()):
                    queue.append((u, v, a, back))
        self.hypotheses = sorted(result)
        return self.hypotheses

    def investigate(self, s):
        """Score a proposed crossing by the number of steps it could save."""
        options = [(x, a, y) for x, a, y in self.bridges()
                   if y in self.policy and self.blocked[x][a][0] <= self.t]
        if not options:
            return
        parents, dist, queue = {}, {s: 0}, deque([s])
        while queue:
            u = queue.popleft()
            for b, (v, _, end) in self.graph.get(u, {}).items():
                if not end and v not in dist:
                    parents[v] = (u, b)
                    dist[v] = dist[u] + 1
                    queue.append(v)
        candidates = [(dist[x]+1+self.policy[y][1], self.blocked[x][a][0], x, a)
                      for x, a, y in options if x in dist]
        if candidates:
            cost, _, x, a = min(candidates)
            if cost < self.policy[s][1]:
                self.plan.append(a)
                while s != x:
                    x, b = parents[x]
                    self.plan.appendleft(b)
                self.probes += 1
                self.seek = False

    def act(self, s):
        first, self.at_start = self.at_start, False
        if self.plan:
            return self.plan.popleft()
        self.compile()
        if first and self.check and not self.on_path and s in self.policy:
            self.investigate(s)
            if self.plan:
                return self.plan.popleft()
        if s not in self.policy or self.seek:
            self.seek = False
            self.frontier(s)
            if self.plan:
                return self.plan.popleft()
        if s not in self.policy:
            return self.rng.randrange(self.k)
        # Recheck overdue self-loops only at a state on the current route.
        if self.on_path and self.t >= self.next_check:
            due = [(stamp, b) for b, (stamp, _) in self.blocked.get(s, {}).items()
                   if stamp <= self.t]
            if due:
                self.next_check = self.t + 6
                self.probes += 1
                return min(due)[1]
        return self.policy[s][0]

    def learn(self, s, a, z, r, done):
        self.t += 1
        row = self.graph.setdefault(s, {})
        old, edge = row.get(a), (z, r, done)
        if old != edge:
            if old is not None:
                self.conflicts += 1
                self.events.append((self.t, s, a, old[0], z))
                self.plan.clear()
            row[a] = edge
            self.dirty = True
            self.hypotheses = None
        timers = self.blocked.setdefault(s, {})
        if s == z and not done:
            delay = min(256, 2 * timers.get(a, (0, 16))[1])
            timers[a] = self.t + delay, delay
        else:
            timers.pop(a, None)

    def predict(self, s, rng):
        self.compile()
        return self.policy[s][0] if s in self.policy else rng.randrange(self.k)


def make(method, actions, seed):
    if method not in METHODS:
        raise ValueError(method)
    return (TD if method in BASE else Echo)(method, actions, seed)
