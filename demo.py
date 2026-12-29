"""Replay an actual run, including the route before and after the change."""
import argparse
from agents import make
from tasks import phases, BUDGET


def replay(seed, task='Open', method='ECHO'):
    agent = make(method, 4, seed)
    history = []
    for phase, world in enumerate(phases(task, seed), 1):
        path = []
        for t in range(BUDGET[task]):
            if not path:
                s = world.starts[0]
                agent.begin()
                path = [s]
            a = agent.act(s)
            z, r, end = world.table[s][a]
            agent.learn(s, a, z, r, end)
            path.append(z)
            s = z
            if end or len(path)-1 == world.horizon:
                if end:
                    history.append((phase, agent.t, path))
                path = []
        agent.compile()
        print(f'phase={phase} learned length={agent.policy.get(40, (None, None))[1]}',
              f'probes={agent.probes} conflicts={agent.conflicts}')
    print('step, state, action, former prediction, observed successor:', agent.events)
    if agent.events:
        change = agent.events[0][0]
        before = [x for x in history if x[1] < change]
        after = [x for x in history if x[1] >= change]
        if before and after:
            for _, step, path in (before[-1], after[0]):
                print(f't={step} ({len(path)-1} steps)', ' -> '.join(map(str, path)))
    print('missing actions:', {s: sorted(set(range(4))-set(agent.graph.get(s, {})))
          for s in range(60) if len(agent.graph.get(s, {})) < 4 and s != 49})
    return agent, history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=30)
    parser.add_argument('--task', choices=['Open','Close','Shift'], default='Open')
    parser.add_argument('--agent', choices=['ECHO','NoCheck','OnPath'], default='ECHO')
    args = parser.parse_args()
    replay(args.seed, args.task, args.agent)
