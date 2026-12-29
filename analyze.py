"""Recreate paired comparisons and figures from the 30-seed CSVs."""
import argparse
import csv
from statistics import mean, median, stdev
from math import sqrt
from pathlib import Path
from agents import METHODS, BASE
from tasks import BUDGET
from run import save


def read(folder, file):
    with (folder / file).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def rows_by_task(data):
    # Use post-change measurements for the three changing tasks.
    values = {}
    for r in data:
        task, m, seed = r['task'], r['agent'], int(r['seed'])
        if task in ('Open', 'Close', 'Shift') and r['phase'] == '1':
            continue
        key = task, m, seed
        assert key not in values
        values[key] = r
    seeds = sorted(set(k[2] for k in values))
    assert len(seeds) == 30, 'Use 30 paired seeds for t(29) intervals'
    return {t: {m: [float(values[t, m, s]['efficiency']) for s in seeds]
                for m in METHODS} for t in BUDGET}


def compare(table, folder):
    rows = []
    macro = {m: [mean(col) for col in zip(*(table[t][m] for t in table))]
             for m in METHODS}
    for t, series in list(table.items()) + [('Macro', macro)]:
        best = max(BASE, key=lambda m: mean(series[m]))
        for m in METHODS[:-1]:
            diff = [100*(x-y) for x, y in zip(series['ECHO'], series[m])]
            delta = mean(diff)
            half = 2.04523 * stdev(diff) / sqrt(len(diff))
            rows.append([t, m, *[round(x, 4) for x in (delta, delta-half, delta+half)],
                         sum(x > 0 for x in diff), diff.count(0), sum(x < 0 for x in diff)])
        print(t, ' '.join(f'{100*mean(series[m]):.2f}' for m in METHODS),
              'best external:', best)
    save(folder/'paired.csv', 'task comparator delta_pp low95 high95 wins ties losses', rows)


def diagnostics(data, folder):
    for name in ('Open', 'Close', 'Shift'):
        for m in ('NoCheck', 'OnPath', 'ECHO', 'Dyna+Low'):
            group = [r for r in data if r['task'] == name and r['agent'] == m and r['phase']=='2']
            times = [int(r['first_opt']) for r in group if r['first_opt']]
            print(name, m, 'first optimal:', len(times), median(times) if times else '-',
                  'final optimal:', sum(float(r['spl']) == 1 for r in group),
                  'SPL:', round(mean(float(r['spl']) for r in group), 4))
    events = read(folder, 'events.csv')
    for task in ('Open', 'Close', 'Shift'):
        first = {}
        for r in events:
            if r['task'] == task and r['agent'] == 'ECHO':
                first.setdefault(int(r['seed']), int(r['step'])-3000)
        print(task, 'detected:', len(first), 'median delay:', median(first.values()) if first else '-')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path, default=Path('results'), nargs='?')
    folder = ap.parse_args().folder
    data = read(folder, 'runs.csv')
    table = rows_by_task(data)
    print('Task', *METHODS)
    compare(table, folder)
    diagnostics(data, folder)
