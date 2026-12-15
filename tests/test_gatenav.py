"""GateNavEnv: rooms split by a gate with a switch on each side, a goal for every agent, distractors; and its scripted expert.

    python tests/test_gatenav.py
"""
import os
import tempfile

import h5py
import numpy as np

from stable_marl.envs import list_envs, make
from stable_marl.envs.gatenav import GateNavEnv, GateNavExpert
from stable_marl.envs.gatenav.env import DISTRACTOR, goal_colour
from stable_marl.envs.transport.env import AGENT_COLOURS, ROLES


def still(env): return {a: np.zeros(2) for a in range(env.num_agents)}


def has(image, colour) -> bool: return bool((image == np.array(colour)).all(-1).any())


def play(env, policy, seed, idle=()):
    "One episode, the agents in `idle` never moving: success, steps, who ever held a switch on purpose."
    env.reset(seed=seed); held = set()
    for t in range(env.max_steps):
        act = dict(enumerate(policy.act(env)))
        held |= {a for a, i in env._intent.items() if i['role'] == 'switch'}
        act.update({a: np.zeros(2) for a in idle})
        _, _, term, trunc, info = env.step(act)
        if term[0] or trunc[0]: break
    return info[0]['success'], t + 1, held


def test_registered():
    for name, agents, rooms, steps in (('GateNav-2x2-v0', 2, 4, 300), ('GateNav-3x3-v0', 2, 9, 500), ('GateNav-3x3-3Agents-v0', 3, 9, 500)):
        assert name in list_envs()
        env = make(name); obs, info = env.reset(seed=0)
        assert (env.num_agents, env.num_rooms, env.max_steps, env.num_distractors) == (agents, rooms, steps, 0)
        assert all(env.observation_space[a].contains(obs[a]) for a in obs) and env.state().shape == env.state_space.shape
        assert info[0]['goal'].shape == obs[0]['pixels'].shape == (128, 128, 3) and info[0]['goal_position'].shape == (2,)
    for bad in (dict(crossers=3), dict(agents=1), dict(rooms=(1, 3)), dict(boxes=(1,))):
        try: GateNavEnv(**bad)
        except AssertionError: continue
        raise RuntimeError(f'{bad} accepted')
    print('  registered: 2x2 and 3x3 rooms with 2 agents, 3x3 with 3')


def test_layouts():
    crossing = {2: [], 3: []}
    for agents, rooms in ((2, (2, 2)), (2, (3, 3)), (3, (3, 3))):
        env = GateNavEnv(agents=agents, rooms=rooms, smooth=1, image_size=16)
        for seed in range(40):
            env.reset(seed=seed); a, b, c, _ = env.doors[env.gate_door]
            assert env._rooms_from(a, without=env.gate_door) == env.near_rooms and b not in env.near_rooms   # no way round the gate
            assert [env.side(s) for s in env.switches] == [0, 1]                  # a switch on each side
            assert not {env.room_at(s) for s in env.switches} & {a, b}            # in another room than the gate's
            assert env.crosses.any() and not env.gate_open and not env.at_goal().any()
            for p, g, x in zip(env.agent_pos, env.goals, env.crosses):
                assert (env.side(p) != env.side(g)) == x and env.room_at(p) != env.room_at(g)
            crossing[agents].append(int(env.crosses.sum()))
    assert set(crossing[2]) == {1, 2} and set(crossing[3]) == {1, 2, 3}           # by default, drawn
    env = GateNavEnv(agents=3, crossers=3, smooth=1, image_size=16)
    for seed in range(10): env.reset(seed=seed); assert env.crosses.all()
    two, three, dots = (GateNavEnv(agents=n, distractors=d, smooth=1, image_size=16) for n, d in ((2, 0), (3, 0), (2, 2)))
    for e in (two, three, dots): e.reset(seed=4)
    assert np.allclose(two.switches, three.switches) and all(np.allclose(p[2], q[2]) for p, q in zip(two.doors, three.doors))   # not the agents' number
    assert np.allclose(two.goals, dots.goals) and np.allclose(two.agent_pos, dots.agent_pos)                                  # nor the distractors
    s = dots.state(); dots.reset(seed=4); assert np.allclose(s, dots.state())     # the seed decides everything
    extra = GateNavEnv(extra_doors=2, smooth=1, image_size=16)
    for seed in range(10):
        extra.reset(seed=seed); a, b, _, _ = extra.doors[extra.gate_door]
        assert b not in extra._rooms_from(a, without=extra.gate_door) and len(extra.doors) == 10
    print('  layouts: the gate is the only way between its sides, a switch out of sight on each, goals where `crossers` says (120 layouts)')


def test_gate():
    env = GateNavEnv(smooth=1, image_size=16); env.reset(seed=0)
    _, _, c, n = env.doors[env.gate_door]; s0 = env.gate_side
    def put(a, p): env.agent_bodies[a].position = tuple(p); env.agent_bodies[a].velocity = (0, 0)
    for k in (0, 1):                                                              # either switch opens it, from either side
        put(0, c + s0 * n * 0.2); put(1, env.room_centre(env.room_at(env.switches[k])) if np.linalg.norm(env.room_centre(env.room_at(env.switches[k])) - env.switches[k]) > 0.25 else env.switches[k] + np.array([0.2, 0.2]))
        for _ in range(8): env.step({0: -s0 * n, 1: np.zeros(2)})
        assert not env.gate_open and env.side(env.agent_pos[0]) == 0             # shut: it stops the agent
        put(1, env.switches[k]); env.step(still(env)); assert env.gate_open
        for _ in range(6): env.step({0: -s0 * n, 1: np.zeros(2)})
        assert env.side(env.agent_pos[0]) == 1                                    # through
        put(1, env.switches[k] + np.array([0.2, 0.0])); env.step(still(env)); assert not env.gate_open
    print('  gate: stops an agent; opens on either switch; shuts when it is let go')


def test_success_and_reward():
    env = GateNavEnv(smooth=1, image_size=16); env.reset(seed=1); start = env._goal_distances().sum()
    env.agent_bodies[0].position = tuple(env.goals[0])
    _, r, term, _, info = env.step(still(env))
    assert info[0]['at_goal'] and not info[1]['at_goal'] and info[0]['arrived'] == 1 and not term[0]   # one is not enough
    env.agent_bodies[1].position = tuple(env.goals[1])
    _, r2, term, _, info = env.step(still(env))
    assert all(term.values()) and info[0]['success'] and r2[0] == r2[1]
    assert abs(r[0] + r2[0] - (start + 1 - env._goal_distances().sum())) < 1e-6   # the way covered, plus 1
    print('  success: only with every agent at its goal at once; reward: the way covered, plus 1')


def test_views():
    env = GateNavEnv(agents=3, see='all', view=12., image_size=240, distractors=2, smooth=1)   # everything in view
    obs, info = env.reset(seed=3); world = env.render()
    for a in range(3):
        assert [has(obs[a]['pixels'], goal_colour(b)) for b in range(3)] == [b == a for b in range(3)]   # its own goal only
        assert has(world, goal_colour(a)) and has(world, AGENT_COLOURS[a]) and has(obs[a]['pixels'], DISTRACTOR)
        assert [has(info[a]['goal'], AGENT_COLOURS[b]) for b in range(3)] == [b == a for b in range(3)]   # alone in its goal image
        assert not has(info[a]['goal'], DISTRACTOR)
    env = GateNavEnv(smooth=1); obs, info = env.reset(seed=0)
    env.agent_bodies[0].position = tuple(env.goals[0])                             # at its goal, it sees its goal image
    env.agent_bodies[1].position = tuple(env.room_centre(next(r for r in range(9) if abs(r // 3 - env.room_at(env.goals[0]) // 3) == 2 or abs(r % 3 - env.room_at(env.goals[0]) % 3) == 2)))
    assert (env._view(0) == info[0]['goal']).all()
    print("  views: an agent sees its own goal, never another's; its goal image is what it sees there, alone")


def test_distractors():
    env = GateNavEnv(distractors=2, smooth=1, image_size=16); env.reset(seed=0); bare = GateNavEnv(smooth=1, image_size=16); bare.reset(seed=0)
    a, b = GateNavExpert(seed=0), GateNavExpert(seed=0); jumps = 0; far = []
    for seed in range(5):
        env.reset(seed=seed); bare.reset(seed=seed)
        for t in range(200):
            before = env._dots.copy()
            _, _, term, _, _ = env.step(dict(enumerate(a.act(env)))); bare.step(dict(enumerate(b.act(bare))))
            assert np.array_equal(env.agent_pos, bare.agent_pos)                  # they change nothing in the task
            move = np.linalg.norm(env._dots - before, axis=1); far += move[move <= 0.101].tolist(); jumps += int((move > 0.101).sum())
            assert (env._dots > 0).all() and (env._dots < env.width).all()
            if term[0]: break
    n = len(far) + jumps
    assert np.median(far) > 0.09 and 0.5 < jumps / n * env.distractor_jump < 1.5, (np.median(far), jumps, n)
    print(f'  distractors: at the agents\' top speed, a jump every {n / jumps:.0f} steps; the agents move exactly as without them')


def test_expert():
    for name in ('GateNav-2x2-v0', 'GateNav-3x3-v0', 'GateNav-3x3-3Agents-v0'):
        env = make(name, smooth=1, image_size=16); res = [play(env, GateNavExpert(seed=s), s) for s in range(20)]
        assert sum(r[0] for r in res) >= 19, (name, res)
        print(f'  expert: {name} {sum(r[0] for r in res)} of 20, median {np.median([r[1] for r in res]):.0f} steps')
    for agents in (2, 3):                                                         # everybody crosses: two hold the gate in turn
        env = GateNavEnv(agents=agents, crossers=agents, smooth=1, image_size=16)
        res = [play(env, GateNavExpert(seed=s), s) for s in range(10)]
        assert all(r[0] and len(r[2]) == 2 for r in res), res
    for behaviour in ('noisy', 'random'):
        env = GateNavEnv(smooth=1, image_size=16); env.reset(seed=0); pol = GateNavExpert(weights={behaviour: 1}, seed=0)
        for _ in range(20): env.step(dict(enumerate(pol.act(env))))


def test_needs_help():
    "Alone, with the others standing still, nobody gets through the gate."
    for agents in (2, 3):
        env = GateNavEnv(agents=agents, crossers=agents, smooth=1, image_size=16, max_steps=200)
        for seed in range(4):
            for mover in range(agents):
                env.reset(seed=seed); side = env.side(env.agent_pos[mover]); pol = GateNavExpert(seed=seed)
                for _ in range(env.max_steps):
                    act = {a: np.zeros(2) for a in range(agents)}
                    st = pol._episode(env)
                    if 'first' not in st: pol._choose(env, st)
                    st['first'], st['relief'] = -1, None                          # nobody holds it: straight to its goal
                    act[mover] = pol.act(env)[mover]
                    env.step(act); assert env.side(env.agent_pos[mover]) == side, (agents, seed, mover)
    print('  needs help: with the others still, no agent gets through (2 and 3 agents)')


def test_rounds():
    env = GateNavEnv(rounds=3, max_steps=1000, smooth=1, image_size=16)
    for seed in range(5):
        env.reset(seed=seed); pol = GateNavExpert(seed=seed); goals, n = env.goals.copy(), 0
        for t in range(env.max_steps):
            _, r, term, trunc, info = env.step(dict(enumerate(pol.act(env))))
            assert (info[0]['goal_position'] == env.goals[0].astype(np.float32)).all()   # the info has the goal of the next action
            if info[0]['round'] > n:
                n += 1; assert info[0]['arrived'] == 2 and term[0] == (n == 3) == info[0]['success'] and r[0] > 0.8
                if n < 3:
                    assert np.abs(env.goals - goals).max() > 0 and env.crosses.any() and not env.at_goal().any()
                    assert all((env.side(p) != env.side(g)) == x for p, g, x in zip(env.agent_pos, env.goals, env.crosses)); goals = env.goals.copy()
            if term[0] or trunc[0]: break
        assert n == 3, (seed, n)
    env = make('GateNav-3x3-3Agents-v0', rounds=None, max_steps=400, smooth=1, image_size=16); env.reset(seed=0); pol = GateNavExpert(seed=0)
    for t in range(400): _, _, term, trunc, info = env.step(dict(enumerate(pol.act(env)))); assert not term[0] and trunc[0] == (t == 399)
    assert info[0]['round'] >= 3
    print(f'  rounds: three in a row in 5 of 5 layouts; with no limit, {info[0]["round"]} in 400 steps (3 agents)')


def test_floors():
    "A goal image tells the goal's room: by the colour around the agent."
    from stable_marl.envs.transport.env import FLOOR, ROOM_COLOURS
    env = GateNavEnv(smooth=1, image_size=64); seen = set()
    for seed in range(30):
        _, info = env.reset(seed=seed)
        for a in range(2):
            counts = [(info[a]['goal'] == np.array(c)).all(-1).sum() for c in ROOM_COLOURS]; room = int(np.argmax(counts))
            assert room == env.room_at(env.goals[a]), (seed, a); seen.add(room)
    plain = GateNavEnv(smooth=1, floors='plain'); _, info = plain.reset(seed=0)
    assert has(info[0]['goal'], FLOOR) and not any(has(info[0]['goal'], c) for c in ROOM_COLOURS)
    assert len(seen) == 9
    print("  floors: the goal's room can be read from the goal image in 60 of 60")


def test_collect():
    from stable_marl.world.world import World
    w = World('GateNav-2x2-v0', num_envs=2); w.set_policy(GateNavExpert(seed=0))
    path = os.path.join(tempfile.mkdtemp(), 'ds.h5'); w.collect(path, episodes=4, seed=0, progress=False)
    with h5py.File(path) as f:
        L, O = f['ep_len'][:], f['ep_offset'][:]
        assert {'pixels', 'goal', 'goal_position', 'action', 'intent_role', 'intent_waypoint', 'intent_slot'} <= set(f.keys())
        ends = O + L - 1
        assert len(L) == 4 and all(f['success'][int(e)].all() for e in ends)
        roles = {ROLES[int(r)] for r in np.unique(f['intent_role'][:]) if r >= 0}
        assert {'switch', 'goal'} <= roles <= {'switch', 'wait', 'cross', 'goal'}, roles
    print(f'  collect: World.collect stores pixels, goal images, actions and intents ({", ".join(sorted(roles))})')


def test_recorded_step():
    from test_transport import check_restore, check_restore_errors
    worst = max(check_restore('GateNav-3x3-v0', GateNavExpert, 15, 25, ({'distractors': 1}, {'rooms': (2, 2)}, {'extra_doors': 1})),
                check_restore('GateNav-3x3-v0', GateNavExpert, 15, 20, (), in_round=1, rounds=None, max_steps=300, distractors=2),
                check_restore('GateNav-3x3-3Agents-v0', GateNavExpert, 15, 25, (), distractors=1))
    env = GateNavEnv(smooth=1); env.reset(seed=0)
    check_restore_errors(env, {'state': env.state(), 'seed': np.array([0]), 'round': np.array([0]), 'terminated': np.array([False])})
    print(f'  recorded step: evaluation starts there (state and images equal, distractors too), the recorded actions stay within {worst:.3f} of the recording')


def test_extra_doors():
    env = make('GateNav-3x3-v0', extra_doors=2, smooth=1, image_size=16)
    for seed in range(200): env.reset(seed=seed); assert len(env.doors) == env.num_rooms + 1
    try: make('GateNav-2x2-v0', extra_doors=1, smooth=1, image_size=16).reset(seed=0)
    except RuntimeError as e: assert 'extra_doors=1' in str(e)                   # the four rooms are a ring: no doorway is the only way
    else: raise AssertionError('a gate that can be walked around')
    print('  extra doors: a gate fits in 200 of 200 layouts with 2; where none can fit, the error says why')


if __name__ == '__main__':
    test_registered()
    test_layouts()
    test_gate()
    test_success_and_reward()
    test_views()
    test_distractors()
    test_expert()
    test_needs_help()
    test_rounds()
    test_floors()
    test_collect()
    test_recorded_step()
    test_extra_doors()
    print('All gate navigation tests passed.')
