"""
RoboFactory's wrist cameras and the expert whose button arm moves early (`TakePhoto`). Needs ManiSkill; the
expert part needs numpy < 2 (mplib 0.1.1) and is skipped otherwise.

    python tests/test_robofactory.py
"""
import importlib.util
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_cameras():
    "The wrist cameras change the images only: same simulation, same spaces, another view."
    from stable_marl.envs import make
    envs = {c: make('RoboFactory-TakePhoto-v0', camera_size=(48, 48), cameras=c) for c in ('scene', 'wrist')}
    obs = {c: e.reset(seed=3)[0] for c, e in envs.items()}
    assert np.array_equal(envs['scene'].state(), envs['wrist'].state())
    assert envs['scene'].observation_space == envs['wrist'].observation_space
    for a in range(4):
        assert np.array_equal(obs['scene'][a]['vector'], obs['wrist'][a]['vector'])
        assert np.abs(obs['scene'][a]['pixels'].astype(int) - obs['wrist'][a]['pixels']).mean() > 5, a
    # a second reset of the same seed shows the same images (the cameras follow the arms back)
    again = envs['wrist'].reset(seed=3)[0]
    assert all(np.abs(again[a]['pixels'].astype(int) - obs['wrist'][a]['pixels']).mean() < 1 for a in range(4))
    for e in envs.values():
        e.close()


def test_expert(layouts=12):
    "The early plan succeeds as often as RoboFactory's and is faster; the share and the seed decide which is played."
    from stable_marl import World
    from stable_marl.data import HDF5Dataset
    from stable_marl.envs import make
    from stable_marl.envs.robofactory import RoboFactoryExpert
    env = make('RoboFactory-TakePhoto-v0', observations=('vector',))
    steps = {}
    for early in (0., 1.):
        expert, steps[early] = RoboFactoryExpert(early=early), []
        for seed in range(layouts):
            env.reset(seed=seed)
            for t in range(400):
                _, _, term, _, info = env.step(dict(enumerate(expert.act(env))))
                if term[0]:
                    break
            assert expert._plans[id(env)]['early'] == bool(early)
            steps[early].append(t + 1 if info[0]['success'] else np.nan)
    ok = {k: np.isfinite(v).mean() for k, v in steps.items()}
    med = {k: np.nanmedian(v) for k, v in steps.items()}
    print('  success', ok, 'median steps', med)
    assert min(ok.values()) >= 0.7 and med[1.] < med[0.] - 25
    mixed, played = RoboFactoryExpert(early=0.5), []
    for seed in list(range(8)) * 2:
        env.reset(seed=seed)
        played.append(mixed.plan(env)['early'])
    assert played[:8] == played[8:] and 0 < sum(played) < 16
    lift = make('RoboFactory-LiftBarrier-v0', observations=('vector',))
    lift.reset(seed=0)
    for bad in (lambda: RoboFactoryExpert(early=0.5).plan(lift), lambda: RoboFactoryExpert(early=2)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError('accepted')
    with tempfile.TemporaryDirectory() as tmp:                     # through a World, two envs at once, from the wrist cameras
        world = World('RoboFactory-TakePhoto-v0', num_envs=2, camera_size=(32, 32), cameras='wrist', max_episode_steps=250)
        world.set_policy(RoboFactoryExpert(early=0.5))
        world.collect(f'{tmp}/photo.h5', episodes=2, seed=0, progress=False)
        ds = HDF5Dataset(path=f'{tmp}/photo.h5', num_steps=2)
        assert ds[0]['pixels'].shape == (2, 4, 32, 32, 3) and len(ds.lengths) == 2 and max(ds.lengths) < 250, ds.lengths


if __name__ == '__main__':
    if importlib.util.find_spec('mani_skill') is None:
        print('skipped: ManiSkill is not installed')
        sys.exit(0)
    test_cameras()
    print('ok  test_cameras')
    if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
        print('RoboFactory cameras passed; the expert was skipped (needs numpy < 2).')
        sys.exit(0)
    test_expert()
    print('ok  test_expert')
    print('All RoboFactory tests passed.')
