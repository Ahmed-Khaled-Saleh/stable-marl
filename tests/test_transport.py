"""TransportEnv: rooms, boxes that need k agents pushing together, and its scripted expert.

    python tests/test_transport.py
"""
import os
import tempfile

import h5py
import numpy as np

from stable_marl.envs import make, list_envs
from stable_marl.envs.transport import TransportEnv, TransportExpert


def test_registered():
    assert {'Transport-2x2-v0', 'Transport-3x3-v0', 'TransportGate-2x2-v0', 'TransportGate-3x3-v0',
            'TransportGate-3x3-3Agents-v0'} <= set(list_envs())
    env = make('Transport-2x2-v0')
    obs, info = env.reset(seed=0)
    assert env.num_agents == 2 and len(env.box_needs) == 1
    assert obs[0]['pixels'].shape == (128, 128, 3) and obs[0]['pixels'].dtype == np.uint8
    assert env.action_space[0].shape == (2,) and env.state().shape == env.state_space.shape
    print('  registered: Transport-2x2-v0, Transport-3x3-v0; pixels 128x128x3, 2-D actions')


def test_layouts():
    for rooms in ((2, 2), (3, 3)):
        env = TransportEnv(rooms=rooms, agents=2)
        for seed in range(20):
            env.reset(seed=seed)
            assert len(env.doors) == env.num_rooms - 1                       # a spanning tree: every room reachable
            assert all(np.isfinite(env.route(env.room_centre(r), env.zone)[0]) for r in range(env.num_rooms))
            assert env.room_at(env.box_pos[0]) != env.zone_room
            assert len({env.room_at(p) for p in env.agent_pos}) == 2           # 'apart'
    env = TransportEnv(); env.reset(seed=3); s = env.state(); env.reset(seed=3)
    assert np.allclose(s, env.state())                                         # the seed decides everything
    a, b = TransportEnv(agents=2), TransportEnv(agents=4, boxes=(2,))
    a.reset(seed=4); b.reset(seed=4)
    assert np.allclose(a.zone, b.zone) and np.allclose(a.box_pos, b.box_pos)    # the layout ignores the number of agents
    print('  layouts: spanning trees, boxes outside the zone room, agents apart, reproducible (40 layouts)')


def _push(n, needs=2):
    "Move the box (needing `needs` agents) along x with `n` agents behind it for 20 steps: how far it goes."
    env = TransportEnv(agents=3, boxes=(needs,)); env.reset(seed=0)
    b, h = env.box_pos[0], env.box_size / 2 + env.agent_radius + 0.002
    for a in range(n): env.agent_bodies[a].position = tuple(b + [-h, (a - (n - 1) / 2) * 0.085])
    x0 = env.box_pos[0][0]
    for _ in range(20): env.step({a: np.array([1.0 if a < n else 0.0, 0.0]) for a in range(3)})
    return env.box_pos[0][0] - x0


def test_friction():
    assert _push(1, needs=2) < 0.02 and _push(2, needs=2) > 0.2
    assert _push(2, needs=3) < 0.02
    assert _push(1, needs=1) > 0.2
    print(f'  friction: box for 2 moves {_push(1):.3f} with one agent, {_push(2):.2f} with two; box for 3 stays with two')


def test_views():
    env = TransportEnv()
    obs, _ = env.reset(seed=0)
    S = env.image_size
    for a in range(2):
        assert tuple(obs[a]['pixels'][S // 2, S // 2]) == env_colour(a)          # the agent is at the centre
    # line of sight: at a room's centre, off the doorway's line, nothing of the next room; in front of it, a cone of it
    env.reset(seed=5)
    a, b, c, n = env.doors[0]
    t = np.array([-n[1], n[0]])
    def seen_beyond(pos):
        env.agent_bodies[0].position = tuple(pos)
        o = env._observations()[0]['pixels']
        col, row = env._pixel(env._local, pos); k = env.smooth                 # the local canvas is drawn at k times
        r0, c0 = row - S * k // 2, col - S * k // 2
        rooms = env._local['rooms'][r0 + k // 2:r0 + S * k:k, c0 + k // 2:c0 + S * k:k]   # each pixel's room
        return int(((rooms == b) & (o != np.array(env_colour(1))).any(-1) & (o == np.array((235, 235, 235))).all(-1)).sum())
    near, far = seen_beyond(c - n * 0.12), seen_beyond(c - n * 0.4 + t * 0.3)
    assert near > 200 and seen_beyond(c - n * 0.12) > seen_beyond(c - n * 0.35) and far < near, (near, far)
    from stable_marl.envs.transport.env import WALL, HIDDEN
    env.agent_bodies[0].position = (env.agent_radius + 0.1, env.agent_radius + 0.1)   # in a corner of the world
    o = env._observations()[0]['pixels']
    assert (o[:S // 4, :S // 4] == WALL).all(-1).all() and not (o[:S // 4, :S // 4] == HIDDEN).all(-1).any()   # outside: black
    room = TransportEnv(see='room'); o, _ = room.reset(seed=0)                 # 'room': the other agent, in another room, hidden
    assert not any((o[a]['pixels'] == env_colour(1 - a)).all(-1).any() for a in range(2))
    seen = TransportEnv(see='all'); o2, _ = seen.reset(seed=0)
    assert (o2[0]['pixels'] != o[0]['pixels']).any()
    print(f'  views: each agent at its image centre; through a doorway it sees {near} px of the next room close up, '
          f'fewer further back; walls hide the rest')

def test_global_view():
    env = TransportEnv(global_view=True, global_size=96)
    obs, _ = env.reset(seed=2)
    assert env.observation_space[0]['global'].shape == obs[0]['global'].shape == (96, 96, 3)
    assert (obs[0]['global'] == obs[1]['global']).all() and (obs[0]['global'] == env.render()).all()
    assert all((obs[0]['global'] == env_colour(a)).all(-1).any() for a in range(2))   # both agents, though in different rooms
    assert 'global' not in TransportEnv().reset(seed=2)[0][0]                 # off by default
    big = TransportEnv(rooms=(3, 3), global_view=True); o, _ = big.reset(seed=0)
    assert o[0]['global'].shape == (224, 224, 3) and all((o[0]['global'] == env_colour(a)).all(-1).any() for a in range(2))
    print('  global view: the whole map, the same for every agent, every agent in it (2x2 and 3x3)')


def test_smooth():
    from stable_marl.envs.transport.env import FLOOR, WALL
    hard, soft = TransportEnv(smooth=1, global_view=True), TransportEnv(global_view=True)
    assert soft.smooth == 3 and soft.global_size == 224
    o1, _ = hard.reset(seed=0); o3, _ = soft.reset(seed=0)
    for k in ('pixels', 'global'):
        assert o1[0][k].shape == o3[0][k].shape
        n1, n3 = (len(np.unique(o[0][k].reshape(-1, 3), axis=0)) for o in (o1, o3))
        assert n3 > 2 * n1, (k, n1, n3)                                           # blended edges: many more colours
    S = soft.image_size
    assert tuple(o3[0]['pixels'][S // 2, S // 2]) == env_colour(0)                 # the agent's centre keeps its colour
    same = (o1[0]['pixels'] == o3[0]['pixels']).all(-1).mean()
    assert same > 0.9, same                                                        # only edges change
    print(f'  smooth: same images as smooth=1 but for edges ({same:.0%} of pixels identical); edges blended')


def test_door_positions():
    env, offsets = TransportEnv(), set()
    for seed in range(50):
        env.reset(seed=seed)
        for a, b, c, n in env.doors:
            along = c[1] % env.room_size if n[0] else c[0] % env.room_size     # position along its wall
            assert env.door_margin - 1e-9 <= along <= env.room_size - env.door_margin + 1e-9
            offsets.add(round(float(along), 4))
    walls = {tuple(sorted(map(tuple, (np.round(c, 4) for _, _, c, _ in (env.reset(seed=s), env.doors)[1])))) for s in range(50)}
    assert len(offsets) > 100 and len(walls) == 50
    print(f'  doorways: {len(offsets)} positions in 50 layouts, all within the margins; no two layouts share their walls')


def test_gate():
    from stable_marl.envs.transport.env import GATE, HIDDEN
    env = TransportEnv(boxes=(1,), gate=True)
    for seed in range(40):
        env.reset(seed=seed)
        a, b, c, n = env.doors[env.gate_door]
        near_room = a if a in env.near_rooms else b
        assert env.zone_room not in env.near_rooms and env.room_at(env.box_start[0]) in env.near_rooms
        assert env.room_at(env.switch) in env.near_rooms and env.room_at(env.switch) != near_room
        assert all(env.room_at(p) in env.near_rooms for p in env.agent_pos)
        assert all(np.linalg.norm(env.switch - c2) > 0.4 for _, _, c2, _ in env.doors)
        path = env._box_path()                                                                   # the switch room is off the box's way
        on_way = {env.room_at(path[0])} | {r for q in path[1:-1] for r in env.doors[env._door_at(q)][:2]}
        assert env.room_at(env.switch) not in on_way
    assert env.state().shape == env.state_space.shape
    env.reset(seed=0); a, b, c, n = env.doors[env.gate_door]
    env.agent_bodies[0].position = tuple(c + env.gate_side * n * 0.2)
    out = env.room_centre(env.room_at(env.switch))
    env.agent_bodies[1].position = tuple(out + 0.3 * (out - env.switch) / (np.linalg.norm(out - env.switch) + 1e-9))
    walk = {0: -env.gate_side * n, 1: np.zeros(2)}
    for _ in range(15): env.step(walk)
    assert not env.gate_open and env.gate_side * np.dot(env.agent_pos[0] - c, n) > 0          # shut: it stops the agent
    o = env._observations()[0]['pixels']
    assert (o == GATE).all(-1).any()                                                             # and the agent sees it
    env.agent_bodies[1].position = tuple(env.switch)
    for _ in range(4): env.step({0: np.zeros(2), 1: np.zeros(2)})
    assert env.gate_open
    env.agent_bodies[0].position = tuple(c)                                                      # someone in the doorway
    env.agent_bodies[1].position = tuple(out)
    env.step({0: np.zeros(2), 1: np.zeros(2)})
    assert env.gate_open                                                                         # it waits for the doorway to clear
    env.agent_bodies[0].position = tuple(c - env.gate_side * n * 0.3)
    env.step({0: np.zeros(2), 1: np.zeros(2)})
    assert not env.gate_open
    done, waited, late = [], 0, 0
    for seed in range(20):
        policy = TransportExpert(seed=seed); env.reset(seed=seed)
        roles = {r['role'] for r in policy.intent(env).values()}
        assert 'push' in roles and roles <= {'push', 'wait', 'switch'}; late += 'wait' in roles   # mostly, the holder sets off later
        for t in range(env.max_steps):
            waited += (not env.gate_open) and policy._episode(env).get('at_gate', False)
            _, _, term, trunc, _ = env.step(dict(enumerate(policy.act(env))))
            if term[0] or trunc[0]: break
        done.append(term[0])
    assert sum(done) >= 18, done
    print(f'  gate: blocks and is seen; opens on the switch; waits for a clear doorway; expert delivers in {sum(done)} of 20, boxes waited at the shut gate {waited} steps')
    assert waited > 0 and late >= 10, (waited, late)


def test_three_agents():
    "Two push, one holds the switch: the expert delivers, and with any one of the three standing still nobody does."
    env = make('TransportGate-3x3-3Agents-v0', smooth=1)
    assert env.num_agents == 3 and env.box_needs == (2,) and env.gate and env.max_steps == 500

    def play(seed, still=None):
        "One episode, with the agent in the role `still` (a pusher, 0 or 1, or 'holder') never moving."
        env.reset(seed=seed); pol = TransportExpert(seed=seed)
        roles = {a: r['role'] for a, r in pol.intent(env).items()}
        push = [a for a, r in roles.items() if r == 'push']
        assert len(push) == 2, roles                                           # the third one holds the switch
        idle = None if still is None else (set(range(3)) - set(push)).pop() if still == 'holder' else push[still]
        opened = False
        for t in range(env.max_steps):
            act = dict(enumerate(pol.act(env)))
            if idle is not None: act[idle] = np.zeros(2)
            _, _, term, trunc, info = env.step(act)
            opened |= bool(env.gate_open)
            if term[0] or trunc[0]: break
        return info[0]['success'], t + 1, opened

    res = [play(seed) for seed in range(20)]
    assert sum(r[0] for r in res) >= 18, res
    for seed in range(3):
        for still in (0, 1, 'holder'):
            success, _, opened = play(seed, still)
            assert not success, (seed, still)
            assert still != 'holder' or not opened, seed                         # nobody else opens the gate
    print(f"  three agents: the expert delivers in {sum(r[0] for r in res)} of 20 layouts, median {np.median([r[1] for r in res]):.0f} steps; never with one of them standing still")


def test_bad_actions():
    env = TransportEnv(boxes=(1,), gate=True); env.reset(seed=0); before = env.agent_pos.copy()
    env.step({0: np.array([np.nan, 0.5]), 1: np.array([np.inf, -np.inf])})          # taken as no move
    assert np.isfinite(env.agent_pos).all() and np.abs(env.agent_pos - before).max() < 1e-6
    env.step({0: np.array([5.0, 5.0]), 1: np.zeros(2)})                             # capped at norm 1
    assert np.linalg.norm(env.agent_vel[0]) <= env.speed * 1.1
    print('  bad actions: nan / inf are no move, large ones capped')


def test_pool_and_intent():
    import tempfile, os, h5py
    from stable_marl.envs.transport.env import ROLES
    from stable_marl.policy import ExpertPolicy
    from stable_marl.world.world import World
    assert isinstance(TransportExpert(), ExpertPolicy)
    envs = [TransportEnv(boxes=(1,), gate=True) for _ in range(2)]; alone = [TransportEnv(boxes=(1,), gate=True) for _ in range(2)]
    shared, own = TransportExpert(seed=0), [TransportExpert(seed=0), TransportExpert(seed=0)]
    for e, r, s in zip(envs, alone, (1, 2)): e.reset(seed=s); r.reset(seed=s)
    for t in range(120):                                                         # one policy, two envs, in turn
        for e, r, p in zip(envs, alone, own):
            e.step(dict(enumerate(shared.act(e)))); r.step(dict(enumerate(p.act(r))))
        assert all(np.array_equal(e.agent_pos, r.agent_pos) for e, r in zip(envs, alone)), t
    env = TransportEnv(boxes=(1,), gate=True); pol = TransportExpert(seed=5); _, info = env.reset(seed=11)
    assert info[0]['intent_role'] == -1 and np.isnan(info[0]['intent_waypoint']).all()
    for t in range(40):                                                          # step t's info: the intent behind action t
        a = pol.act(env); want = {k: dict(v) for k, v in pol.intent(env).items()}
        _, _, _, _, info = env.step(dict(enumerate(a)))
        assert all(info[g]['intent_role'] == ROLES.index(want[g]['role']) for g in range(2))
    _, _, _, _, info = env.step({0: np.zeros(2), 1: np.zeros(2)})               # no policy recorded: -1
    assert info[0]['intent_role'] == -1
    w = World('TransportGate-2x2-v0', num_envs=2); w.set_policy(TransportExpert(seed=0))
    d = tempfile.mkdtemp(); path = os.path.join(d, 'ds.h5'); w.collect(path, episodes=4, seed=0, progress=False)
    with h5py.File(path) as f:
        L, O = f['ep_len'][:], f['ep_offset'][:]
        assert {'intent_role', 'intent_box', 'intent_waypoint', 'intent_slot'} <= set(f.keys())
        for e in range(len(L)):
            role, act = f['intent_role'][O[e]:O[e] + L[e]], f['action'][O[e]:O[e] + L[e]]
            assert (role[:-1] >= 0).all() and (role[-1] == -1).all() and np.isnan(act[-1]).all()   # aligned with the action
        succ = sum(bool(f['success'][O[e] + L[e] - 1].all()) for e in range(len(L)))
    assert succ >= 3, succ
    print(f'  pool and intent: one expert drives a pool exactly as alone; World.collect stores the intent, aligned with the action; delivered {succ} of 4')


def test_rounds():
    "Several deliveries per episode: with the gate the box goes back and forth, the same rooms, gate and switch; the holder stays."
    env = make('TransportGate-3x3-v0', smooth=1, image_size=16, rounds=3, max_steps=2000)
    for seed in range(5):
        env.reset(seed=seed); pol = TransportExpert(seed=seed); walls, gate, switch = env._walls(), env.gate_door, env.switch.copy()
        ends, starts = [], [env.room_at(env.box_pos[0]) in env.near_rooms]; total, left = 0., env._distances.sum()
        for t in range(env.max_steps):
            pos = env.agent_pos
            _, r, term, trunc, info = env.step(dict(enumerate(pol.act(env)))); total += r[0]
            if info[0]['round'] > len(ends):
                ends.append(t); assert info[0]['delivered'] == 1 and term[0] == (len(ends) == 3) == info[0]['success']
                if not term[0]:                                                  # a new box and zone, the agents where they were
                    b, z = env.room_at(env.box_pos[0]) in env.near_rooms, env.zone_room in env.near_rooms; starts.append(b)
                    assert b != z and not env.delivered.any() and np.abs(env.agent_pos - pos).max() < 0.12; left += env._distances.sum()
                    path = env._box_path(); assert env.room_at(env.switch) not in env._rooms_on_way(path)
            if term[0] or trunc[0]: break
        assert len(ends) == 3 and starts == [True, False, True], (seed, ends, starts)   # there, back, there again
        assert env._walls() == walls and env.gate_door == gate and (env.switch == switch).all()
        short = 3 * np.sqrt(2) * (env.zone_size / 2 - env.box_size / 4)          # a box is delivered before the zone's centre: at most at a corner
        assert 0 <= 3 + left - total <= short + 1e-6, (total, left)              # the reward: the ways covered, plus 1 per delivery
    again = make('TransportGate-3x3-v0', smooth=1, image_size=16, rounds=3, max_steps=2000); again.reset(seed=4); pol = TransportExpert(seed=4)
    for _ in range(ends[-1] + 1): again.step(dict(enumerate(pol.act(again))))
    assert np.array_equal(again.state(), env.state())                           # reproducible, later rounds too
    env = TransportEnv(smooth=1, image_size=16, rounds=None, max_steps=400); env.reset(seed=0); pol = TransportExpert(seed=0)   # no gate, until max_steps
    for t in range(400): _, _, term, trunc, info = env.step(dict(enumerate(pol.act(env)))); assert not term[0] and trunc[0] == (t == 399)
    assert info[0]['round'] >= 2 and not info[0]['success']
    env = TransportEnv(boxes=(1,), gate=True, smooth=1, image_size=16, rounds=2); env.reset(seed=0)   # everybody beyond the gate: nobody can open it
    far = next(r for r in range(4) if r not in env.near_rooms)
    for a in range(2): env.agent_bodies[a].position = tuple(env.room_centre(far) + [0.15 * a, 0.5])
    env.box_bodies[0][0].position = tuple(env.zone); _, _, term, trunc, _ = env.step({a: np.zeros(2) for a in range(2)})
    assert trunc[0] and not term[0]
    print(f'  rounds: three deliveries in a row in 5 of 5 layouts, the box there and back; without a gate {info[0]["round"]} in 400 steps')


def test_floors():
    from stable_marl.envs.transport.env import BOX_COLOURS, FLOOR, GATE, HIDDEN, ROOM_COLOURS, SWITCH, SWITCH_ON, WALL, ZONE, AGENT_COLOURS
    rooms, others = np.array(ROOM_COLOURS, float), np.array([*AGENT_COLOURS, *BOX_COLOURS.values(), WALL, HIDDEN, ZONE, GATE, SWITCH, SWITCH_ON], float)
    d = np.linalg.norm(rooms[:, None] - np.r_[rooms, others][None], axis=2); d[range(9), range(9)] = 999
    assert len(rooms) == 9 and d.min() > 40, d.min()
    for name in list_envs('transport'): assert make(name).floors == 'rooms', name   # on in every registered environment
    plain, env = (make('TransportGate-3x3-v0', smooth=1, floors=f) for f in ('plain', 'rooms')); o, _ = plain.reset(seed=0); q, _ = env.reset(seed=0)
    assert np.array_equal(plain.state(), env.state())
    for a in range(2):
        here = np.array(ROOM_COLOURS[env.room_at(env.agent_pos[a])])
        changed = (o[a]['pixels'] != q[a]['pixels']).any(-1)
        assert (o[a]['pixels'][changed] == FLOOR).all() and (q[a]['pixels'] == here).all(-1).sum() > 1000   # only the floor changes
        assert not (q[a]['pixels'] == FLOOR).all(-1).any()
    print(f'  floors: a tint for each of 9 rooms, at least {d.min():.0f} (RGB distance) from each other and from everything drawn')


def test_jammed_box():
    "A box left against a wall beside a doorway, where the usual push has no place: the expert gets it out."
    patience, done = TransportExpert.PATIENCE, {}
    try:
        for TransportExpert.PATIENCE in (patience, 10 ** 9):                     # with and without the recovery
            n = 0
            for seed in (3, 33, 36):                                              # layouts where it jams in a later round
                env = make('TransportGate-3x3-v0', smooth=1, image_size=16, rounds=None, max_steps=1000); env.reset(seed=seed); pol = TransportExpert(seed=seed)
                for _ in range(1000): _, _, _, _, info = env.step(dict(enumerate(pol.act(env))))
                n += info[0]['round']
            done[TransportExpert.PATIENCE] = n
    finally: TransportExpert.PATIENCE = patience
    assert done[patience] >= done[10 ** 9] + 10, done
    print(f'  jammed box: {done[patience]} deliveries in 3 x 1000 steps with the recovery, {done[10 ** 9]} without')


def env_colour(a):
    from stable_marl.envs.transport.env import AGENT_COLOURS
    return AGENT_COLOURS[a]


def test_expert():
    env, done = TransportEnv(), []
    for seed in range(20):
        policy = TransportExpert(seed=seed); env.reset(seed=seed)
        for t in range(env.max_steps):
            _, _, term, trunc, _ = env.step(dict(enumerate(policy.act(env))))
            if term[0] or trunc[0]: break
        done.append(term[0])
    assert sum(done) >= 18, done
    for behaviour in ('noisy', 'random'):
        policy = TransportExpert(weights={behaviour: 1}, seed=0); env.reset(seed=0)
        for _ in range(20): env.step(dict(enumerate(policy.act(env))))
    print(f'  expert: delivered in {sum(done)} of 20 layouts (2 agents, one box for 2); noisy and random run')


def check_restore(name, expert, start, offset, changes, in_round=0, **kw):
    """Evaluation from a recorded step (also used by test_gatenav): the environment really is at that step (the state and the images,
    to the pixel), follows the recording under the recorded actions, and is done at the recorded goal. Settings that differ raise."""
    from stable_marl.data import load_dataset
    from stable_marl.world.world import World
    kw = {'smooth': 1, 'image_size': 64, **kw}
    path = os.path.join(tempfile.mkdtemp(), 'ds.h5'); w = World(name, num_envs=2, **kw); w.set_policy(expert(seed=0))
    w.collect(path, episodes=4, seed=10, progress=False); data = load_dataset(path)
    with h5py.File(path) as f: rec = {k: f[k][:] for k in ('state', 'pixels', 'action', 'position', 'round', 'terminated', 'ep_offset', 'ep_len')}

    class Replay:                                                             # the recorded actions, and a look at the real environments
        def set_env(self, env): self.env = env
        def get_action(self, infos):
            envs = [e.unwrapped for e in self.env.envs]
            if not self.seen: self.first = [(e.state(), np.stack([e._view(a) for a in range(e.num_agents)])) for e in envs]
            self.seen.append([e.agent_pos.copy() for e in envs])
            return np.stack([rec['action'][r + len(self.seen) - 1] for r in self.rows])
    worst = 0.
    for episodes in ([0, 1], [2, 3]):
        starts, rows = [], []
        for e in episodes:                                                    # `start` steps into the round, earlier if it is short
            first, n = int(rec['ep_offset'][e]), int(rec['ep_len'][e])
            steps = np.flatnonzero((rec['round'][first:first + n].reshape(n, -1)[:, 0] == in_round) | rec['terminated'][first:first + n].reshape(n, -1)[:, 0])
            starts.append(min(int(steps[0]) + start, int(steps[-1]) - offset)); rows.append(first + starts[-1]); assert starts[-1] >= steps[0], 'choose other steps'
        pol = Replay(); pol.seen, pol.rows = [], rows; w = World(name, num_envs=2, **kw); w.set_policy(pol)
        out = w.evaluate(dataset=data, episodes_idx=episodes, start_steps=starts, goal_offset=offset, eval_budget=offset)
        for i, r in enumerate(rows):
            assert np.allclose(pol.first[i][0], rec['state'][r].reshape(-1, pol.first[i][0].size)[0], atol=1e-5), (name, episodes[i])
            assert np.array_equal(pol.first[i][1], rec['pixels'][r]), (name, episodes[i])
            n = int(out['episode_lengths'][i]); worst = max(worst, max(np.abs(pol.seen[t][i] - rec['position'][r + t]).max() for t in range(n)))
        assert out['episode_successes'].all() and (out['episode_lengths'] > 1).all(), (name, out['episode_lengths'])
    assert worst < 0.1, worst                                                 # the contacts start afresh: close, not exact
    for other in changes:
        try: w = World(name, num_envs=1, **{**kw, **other}); w.set_policy(expert(seed=0)); w.evaluate(dataset=data, episodes_idx=[0], start_steps=[1], goal_offset=offset, eval_budget=2)
        except ValueError as e: assert 'other settings' in str(e), e
        else: raise AssertionError(f'{other}: restored in other settings')
    return worst


def check_restore_errors(env, row):
    "What cannot be restored raises: no seed, another round, a goal that is already reached."
    goal = {'goal_state': row['state'], 'goal_round': np.array([0]), 'goal_terminated': np.array([False])}
    for init, end in (({**row, 'seed': np.array([-1])}, goal), (row, {**goal, 'goal_round': np.array([1])}), (row, goal)):
        try: env.reset(seed=int(row['seed'][0]), options=env.reset_options_from_dataset(init, end))
        except ValueError: continue
        raise AssertionError('restored without an error')


def test_recorded_step():
    worst = max(check_restore('TransportGate-3x3-v0', TransportExpert, 60, 30, ({'gate': False}, {'rooms': (2, 2)}, {'extra_doors': 1})),
                check_restore('TransportGate-3x3-v0', TransportExpert, 60, 30, (), in_round=1, rounds=None, max_steps=500),
                check_restore('TransportGate-3x3-3Agents-v0', TransportExpert, 60, 40, ()))
    env = make('TransportGate-3x3-v0', smooth=1); env.reset(seed=0)
    check_restore_errors(env, {'state': env.state(), 'seed': np.array([0]), 'round': np.array([0]), 'terminated': np.array([False])})
    print(f'  recorded step: evaluation starts there (state and images equal), the recorded actions stay within {worst:.3f} of the recording')


def test_expert_hard():
    "Layouts where the expert got stuck: a pusher shut out by the gate; a box drifting into a corner; a slow rescue."
    steps = []
    for name, seed in (('TransportGate-2x2-v0', 1144), ('TransportGate-3x3-v0', 1024), ('TransportGate-3x3-v0', 1151)):
        env = make(name, smooth=1, image_size=16); env.reset(seed=seed); pol = TransportExpert(seed=seed)
        for t in range(env.max_steps):
            _, _, term, trunc, _ = env.step(dict(enumerate(pol.act(env))))
            if term[0] or trunc[0]: break
        assert term[0], (name, seed); steps.append(t + 1)
    print(f'  hard layouts: delivered in 3 of 3 (in {steps} steps)')


def test_extra_doors():
    for n in (1, 2, 3):
        env = make('TransportGate-3x3-v0', extra_doors=n, smooth=1, image_size=16)
        for seed in range(200):
            env.reset(seed=seed)
            assert len(env.doors) == env.num_rooms - 1 + n and env.box_rooms == env.near_rooms and env.zone_room not in env.near_rooms
            assert env.room_at(env.box_pos[0]) in env.near_rooms and all(env.room_at(p) in env.near_rooms for p in env.agent_pos)
    print('  extra doors: a gate fits in 600 of 600 layouts with 1, 2 and 3 extra doorways')


def test_pymunk_version():
    "The physics is only tested with one pymunk: the pin, and the one installed, are the same."
    import pymunk, re
    pins = re.findall(r"'pymunk([^']*)'", open(os.path.join(os.path.dirname(__file__), '..', 'pyproject.toml')).read())
    assert pins and set(pins) == {f'=={pymunk.version}'}, (pins, pymunk.version)
    print(f'  pymunk: {pymunk.version}, as pinned')


if __name__ == '__main__':
    test_registered()
    test_layouts()
    test_friction()
    test_views()
    test_global_view()
    test_smooth()
    test_door_positions()
    test_expert()
    test_gate()
    test_three_agents()
    test_rounds()
    test_floors()
    test_jammed_box()
    test_bad_actions()
    test_pool_and_intent()
    test_recorded_step()
    test_expert_hard()
    test_extra_doors()
    test_pymunk_version()
    print('All transport tests passed.')
