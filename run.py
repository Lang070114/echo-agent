"""Run paired online trials and save raw results. Python 3.10+, standard library."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from tasks import BUDGET, phases, goal
from agents import METHODS, make


def evaluate(agent, world, d, seed):
    # Read-only evaluation. RNG separate from behavior and training starts.
    rng = Random(50000 + seed)
    starts = world.starts if len(world.starts) > 1 else world.starts * 20
    solved, spl, returns = 0, 0., 0
    for start in starts:
        s = start
        for length in range(1, world.horizon+1):
            a = agent.predict(s, rng)
            s, reward, done = world.table[s][a]
            returns += reward
            if done:
                if goal(reward, done):
                    solved += 1
                    spl += d[start] / length
                break
    return [round(x/len(starts), 7) for x in (solved, spl, returns)]


def train(name, seed, method, worlds):
    rng = Random(10000 + seed)
    agent = make(method, len(worlds[0].table[0]), seed)
    rows, trace = [], []
    for phase, world in enumerate(worlds, 1):
        d, budget = world.distances(), BUDGET[name]
        earned = wins = raw = first = length = 0
        probes, changes = getattr(agent, 'probes', 0), getattr(agent, 'conflicts', 0)
        for t in range(1, budget+1):
            if length == 0:
                agent.begin()
                start = s = rng.choice(world.starts)
            a = agent.act(s)
            z, r, done = world.table[s][a]
            agent.learn(s, a, z, r, done)
            length += 1
            raw += r
            if goal(r, done):
                earned += d[start]
                wins += 1
                if length == d[start] and not first:
                    first = t
            s = z
            if done or length == world.horizon:
                length = 0
            if name in ('Open', 'Close', 'Shift') and t % 300 == 0:
                trace.append([name, seed, method, phase, t, wins, earned])
        frozen = evaluate(agent, world, d, seed)
        rows.append([name, seed, method, phase, budget, wins, raw, earned,
                     round(earned/budget, 7), *frozen, first or '',
                     getattr(agent, 'probes', 0)-probes,
                     getattr(agent, 'conflicts', 0)-changes])
    events = [[name, seed, method, *e] for e in getattr(agent, 'events', [])]
    return rows, trace, events


def trial(pair):
    name, seed = pair
    worlds = phases(name, seed)
    return [train(name, seed, method, worlds) for method in METHODS]


FIELDS = 'task seed agent phase budget wins reward credit efficiency success spl return first_opt probes changes'


def save(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields.split())
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        key = row[0], row[3], row[2]
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        def avg(i):
            return round(mean(row[i] for row in group), 7)
        sd = stdev(row[8] for row in group) if len(group) > 1 else 0
        yield [*key, len(group), avg(8), round(sd, 7), avg(9), avg(10),
               avg(11), avg(5), avg(6), avg(13), avg(14)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--start', type=int, default=30)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=Path('scratch'))
    ap.add_argument('--tasks', choices=list(BUDGET), nargs='+', default=list(BUDGET))
    args = ap.parse_args()
    if min(args.seeds, args.workers) < 1:
        ap.error('seeds and workers must be positive')
    start = perf_counter()
    jobs = [(name, seed) for name in args.tasks
            for seed in range(args.start, args.start + args.seeds)]
    rows, curves, events = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(trial, jobs), 1):
            for a, b, c in batch:
                rows.extend(a)
                curves.extend(b)
                events.extend(c)
            if i % args.seeds == 0:
                print(jobs[i-1][0], 'done', round(perf_counter()-start, 2), 's', flush=True)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    save(out/'runs.csv', FIELDS, rows)
    save(out/'summary.csv', 'task phase agent n efficiency sd success spl return wins reward probes changes',
         summarize(rows))
    save(out/'curves.csv', 'task seed agent phase step wins credit', curves)
    save(out/'events.csv', 'task seed agent step state action old new', events)


if __name__ == '__main__':
    main()
