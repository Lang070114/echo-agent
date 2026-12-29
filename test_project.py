import unittest
from random import Random

from agents import Echo, METHODS, make
from tasks import phases, grid, taxi, BUDGET
from run import train, evaluate


class TaskTests(unittest.TestCase):
    def test_lengths(self):
        expected = dict(Lake4=[6], Lake8=[14], Wind=[15], Cliff=[13],
                        KeyDoor=[21], Open=[17, 9], Close=[9, 17], Wall=[17])
        for name, lengths in expected.items():
            self.assertEqual([list(w.distances().values())[0] for w in phases(name, 0)], lengths)
        for seed in range(30, 60):
            self.assertEqual(phases('Shift', seed)[1].distances()[40],
                             9 + 2*abs(2 + seed % 4 - 4))

    def test_taxi(self):
        w = taxi()
        self.assertEqual(len(w.distances()), 300)
        self.assertEqual(w.table[1][4], (17, -1, False))
        self.assertEqual(w.table[1][5], (1, -10, False))
        self.assertEqual(w.table[97][5], (85, 20, True))
        self.assertEqual(w.table[21][2][0], 21)

    def test_traps_and_door(self):
        self.assertEqual(grid('Lake4').table[1][1], (5, 0, True))
        self.assertEqual(grid('Cliff').table[36][1], (36, -100, False))
        w = grid('KeyDoor')
        self.assertEqual(w.table[23][1][0], 23)
        self.assertEqual(w.table[93][1][0], 94)
        self.assertEqual(w.table[52][2][0], 132)

    def test_valid_transitions(self):
        for task in BUDGET:
            for w in phases(task, 31):
                self.assertTrue(all(0 < x <= w.horizon for x in w.distances().values()))
                for row in w.table:
                    for z, _, _ in row:
                        self.assertTrue(0 <= z < len(w.table))


class AgentTests(unittest.TestCase):
    def test_bridge_is_only_a_hypothesis(self):
        # Two vertically aligned pairs. Only the top crossing is confirmed.
        agent = Echo('ECHO', 4, 0)
        for s, a, z in [(0, 1, 1), (1, 3, 0), (0, 2, 2), (1, 2, 3),
                        (2, 0, 0), (3, 0, 1), (2, 1, 2), (3, 3, 3)]:
            agent.learn(s, a, z, 0, False)
        agent.learn(3, 1, 4, 1, True)
        agent.compile()
        self.assertIn((2, 1, 3), agent.bridges())
        self.assertEqual(agent.policy[2], (0, 4))
        agent.begin()
        self.assertEqual(agent.act(2), 0)  # still cooling down
        agent.t += 32
        agent.begin()
        self.assertEqual(agent.act(2), 1)
        self.assertEqual(agent.predict(2, Random(1)), 0)
        agent.learn(2, 1, 3, 0, False)
        agent.compile()
        self.assertEqual(agent.policy[2], (1, 2))
        agent.learn(2, 1, 2, 0, False)
        agent.compile()
        self.assertEqual(agent.policy[2], (0, 4))

    def test_zero_reward_terminal_is_failure(self):
        agent = Echo('ECHO', 4, 0)
        agent.learn(0, 1, 1, 0, True)
        agent.compile()
        self.assertEqual(agent.policy, {})

    def test_real_steps_and_bounds(self):
        for method in METHODS:
            rows, curve, _ = train('Open', 33, method, phases('Open', 33))
            self.assertEqual(len(curve), 20)
            for row in rows:
                self.assertTrue(0 <= row[7] <= row[4])
                self.assertTrue(0 <= row[10] <= row[9] <= 1)
                self.assertEqual(row[5], row[6])

    def test_evaluation_does_not_change_training(self):
        w = grid('Lake4')
        for method in METHODS:
            agent = make(method, 4, 7)
            agent.begin()
            agent.learn(0, 2, 1, 0, False)
            rng = agent.rng.getstate()
            evaluate(agent, w, w.distances(), 7)
            self.assertEqual(rng, agent.rng.getstate())
            self.assertEqual(agent.t, 1)

    def test_reproducible(self):
        for method in METHODS:
            w = phases('Lake4', 40)
            self.assertEqual(train('Lake4', 40, method, w), train('Lake4', 40, method, w))


if __name__ == '__main__':
    unittest.main()
