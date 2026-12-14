"""
RoomMaze: its layouts (rooms, doorways, reproducible from the seed, the same for any number of agents), its spawns
(far from the goal, or all in one room), and its experts (GoToGoalPolicy; RoomTourPolicy's room tours share out
the rooms and reach the goal).

Run:  python tests/test_roommaze.py
"""
import warnings

import numpy as np

import stable_marl.envs  # registers the envs
from stable_marl.envs import make
from stable_marl.envs.multigrid import GoToGoalPolicy, RoomMazeEnv, RoomTourPolicy
from stable_marl.envs.multigrid.core.constants import Type
from stable_marl.envs.multigrid.expert import goal_distances

warnings.filterwarnings('ignore')


def walls(env):
    return {(x, y) for x in range(env.width) for y in range(env.height)
            if (o := env.grid.get(x, y)) is not None and o.type == Type.wall}


def free_cells(env):
    return [(x, y) for x in range(env.width) for y in range(env.height)
            if (o := env.grid.get(x, y)) is None or o.can_overlap()]


def play(env, policy, seed, steps=None):
    env.reset(seed=seed)
    for t in range(steps or env.max_steps):
        _, _, term, _, _ = env.step(dict(enumerate(policy.act(env))))
        if all(term.values()):
            return True, t + 1
    return False, t + 1


def test_registered():
    env = make('MultiGrid-RoomMaze-31x31-v0', agents=2)
    env.reset(seed=0)
    assert (env.width, env.height) == (31, 31) and env.num_rooms == 9
    obs = env.gen_obs()
    assert obs[0]['pixels'].shape == (224, 224, 3) and obs[0]['image'].shape == (7, 7, 3)
    assert not env.agents[0].see_through_walls
    print('  registered: 31 x 31, 9 rooms, ego views 7 x 7 (224 px)')


def test_layouts():
    env2, env4 = RoomMazeEnv(agents=2), RoomMazeEnv(agents=4)
    for seed in range(20):
        env2.reset(seed=seed)
        layout = (walls(env2), tuple(env2.goal_pos), [(a, b) for a, b, _ in env2.doors])
        env2.reset(seed=seed)
        assert layout == (walls(env2), tuple(env2.goal_pos), [(a, b) for a, b, _ in env2.doors]), 'not reproducible'
        env4.reset(seed=seed)
        assert layout == (walls(env4), tuple(env4.goal_pos), [(a, b) for a, b, _ in env4.doors]), 'depends on the agents'
        # a spanning tree of doorways: 8 for 9 rooms, every room reached, every free cell connected
        assert len(env2.doors) == env2.num_rooms - 1
        reached, todo = {0}, [0]
        while todo:
            for r in env2.room_neighbours(todo.pop()):
                if r not in reached:
                    reached.add(r); todo.append(r)
        assert reached == set(range(env2.num_rooms))
        distance = goal_distances(env2)
        assert all(np.isfinite(distance[c]) for c in free_cells(env2)), 'a free cell cannot reach the goal'
        assert env2.room_at(env2.goal_pos) >= 0
    env = RoomMazeEnv(agents=2, extra_doors=3)
    env.reset(seed=0)
    assert len(env.doors) == env.num_rooms - 1 + 3
    print('  layouts: reproducible, the same for 2 and 4 agents, doorways a spanning tree (+ extra_doors)')


def test_spawns():
    env = RoomMazeEnv(agents=3)
    lengths = []
    for seed in range(30):
        env.reset(seed=seed)
        distance = goal_distances(env)
        for a in env.agents:
            d = distance[tuple(int(v) for v in a.state.pos)]
            assert d >= env.min_goal_spawn_distance and env.room_at(a.state.pos) != env.room_at(env.goal_pos)
            lengths.append(d)
    same = RoomMazeEnv(agents=4, spawn='same_room')
    for seed in range(10):
        same.reset(seed=seed)
        assert len({same.room_at(a.state.pos) for a in same.agents}) == 1
    print(f'  spawns: >= {env.min_goal_spawn_distance} steps from the goal, in another room '
          f'(median {np.median(lengths):.0f} steps); same_room: one room for 4 agents')


def test_experts():
    env = RoomMazeEnv(agents=2)
    results = [play(env, GoToGoalPolicy(), seed) for seed in range(10)]
    assert np.mean([ok for ok, _ in results]) >= 0.9, results
    policy = RoomTourPolicy(weights={'room_tour': 1}, seed=0)
    env.reset(seed=0)
    policy.act(env)
    tours = policy._episodes[id(env)]['tours']
    starts = {env.room_at(a.state.pos) for a in env.agents}
    visited = [r for tour in tours for r in tour]
    assert len(visited) == len(set(visited)) and set(visited) | starts == set(range(env.num_rooms)), tours
    intent = policy.intent(env)
    assert len(intent) == 2 and all(i == -1 or 0 <= i < env.num_rooms for i in intent)
    tours_ok = [play(env, RoomTourPolicy(weights={'room_tour': 1}, seed=seed), seed) for seed in range(10)]
    assert np.mean([ok for ok, _ in tours_ok]) >= 0.8, tours_ok
    print(f'  experts: GoToGoal {np.mean([ok for ok, _ in results]):.0%}, room tours '
          f'{np.mean([ok for ok, _ in tours_ok]):.0%} of 10 episodes; tours share out the rooms')


def test_look_around():
    "Arrived at a room's centre (its tour shortened), an agent turns right three times, unless it heads for the goal."
    from stable_marl.envs.multigrid.core.actions import Action
    env, checked = RoomMazeEnv(agents=2), 0
    for seed in range(5):
        policy = RoomTourPolicy(weights={'room_tour': 1}, tour_epsilon=0, look_around=True, seed=seed)
        env.reset(seed=seed)
        policy.act(env)
        state = policy._episodes[id(env)]
        lengths, pending = [len(t) for t in state['tours']], [[] for _ in env.agents]
        for _ in range(env.max_steps):
            actions = policy.act(env)
            going = state['seen'].any()
            for i, t in enumerate(state['tours']):
                if len(t) < lengths[i] and not going:
                    pending[i] = [int(Action.right)] * 3           # just arrived: three right turns, from this step
                if pending[i] and not going:
                    assert actions[i] == pending[i].pop(), (seed, i, actions[i])
                    checked += 1
                lengths[i] = len(t)
            _, _, term, _, _ = env.step(dict(enumerate(actions)))
            if all(term.values()):
                break
    assert checked > 0
    print(f'  look around: {checked} turns checked, three right turns on reaching each room')


if __name__ == '__main__':
    test_registered()
    test_layouts()
    test_spawns()
    test_experts()
    test_look_around()
    print('All RoomMaze tests passed.')
