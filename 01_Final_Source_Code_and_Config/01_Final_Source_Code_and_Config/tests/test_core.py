import os
import sys

import numpy as np
import pytest

os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.apf_agent import APFAgent
from agents.iifds_agent import IIFDSAgent
from environment.lidar import cast_rays
from environment.obstacles import (
    GOAL_POSITION,
    START_HI,
    START_LO,
    _swept_clearance,
    create_default_field,
    create_random_field,
    sample_free_start,
)
from environment.uav_env import ACTION_MAX, MAX_STEPS, UAVEnv
from utils.runner import make_random_env, run_episode


def test_observation_shape_and_lidar_range():
    env = make_random_env(1)
    obs = env.get_observation()
    assert obs.shape == (33,)
    assert np.all(np.isfinite(obs))


def test_lidar_hits_sphere_in_front():
    field = create_default_field(seed=42)
    env = UAVEnv(obstacle_field=field)
    env.reset([2.0, 2.0, 2.0])
    assert env.get_observation()[9:].min() < 1.0  # at least one beam sees something


@pytest.mark.parametrize("seed", range(20))
def test_random_field_keeps_goal_and_start_free(seed):
    rng = np.random.default_rng(seed)
    field = create_random_field(rng)
    for o in field.all_obstacles:
        assert _swept_clearance(o, GOAL_POSITION) > 0.5
    start = sample_free_start(rng, field)
    assert np.all(start >= START_LO) and np.all(start <= START_HI)


def test_apf_is_trapped_on_default_field():
    env = UAVEnv(obstacle_field=create_default_field(seed=42))
    env.reset([2.0, 2.0, 2.0])
    agent = APFAgent()
    agent.reset()
    stuck = False
    obs = env.get_observation()
    while env.step_count < MAX_STEPS:
        obs, _, done, _ = env.step(agent.act(env, obs))
        stuck |= agent.local_minimum
        if done:
            break
    assert stuck


@pytest.mark.parametrize("factory", [APFAgent, IIFDSAgent])
def test_classical_agent_interface(factory):
    env = make_random_env(3)
    agent = factory()
    agent.reset()
    a = agent.act(env, env.get_observation())
    assert a.shape == (3,) and np.all(np.abs(a) <= ACTION_MAX + 1e-9)
    assert isinstance(agent.status_label(), str)


def test_iifds_reaches_goal_on_default_field():
    env = UAVEnv(obstacle_field=create_default_field(seed=42))
    env.reset([2.0, 2.0, 2.0])
    assert run_episode(env, IIFDSAgent()).success


def test_lidar_noise_only_changes_observation():
    clean = make_random_env(5)
    noisy = make_random_env(5, lidar_noise_std=0.5)
    assert not np.allclose(clean.get_observation()[9:], noisy.get_observation()[9:])
    assert np.allclose(clean.get_observation()[:9], noisy.get_observation()[:9])


def test_trained_agents_load_and_act():
    from agents.apex_nav_agent import ApexNavAgent
    from agents.ddpg_agent import DDPGAgent
    from agents.td3_agent import TD3Agent

    env = make_random_env(7)
    for factory in (DDPGAgent, TD3Agent, ApexNavAgent):
        try:
            agent = factory()
        except FileNotFoundError:
            pytest.skip("checkpoints not trained yet (python train_rl.py --algo ...)")
        agent.reset()
        a = agent.act(env, env.get_observation())
        assert a.shape == (3,) and np.all(np.isfinite(a))


def test_apex_shield_interface_and_shield_engages():
    from agents.apex_shield_agent import ApexShieldAgent

    try:
        agent = ApexShieldAgent()
    except FileNotFoundError:
        pytest.skip('checkpoints not trained yet')
    env = make_random_env(7)
    agent.reset()
    a = agent.act(env, env.get_observation())
    assert a.shape == (3,) and np.all(np.abs(a) <= ACTION_MAX + 1e-9)
    assert 0.0 <= agent.last_beta <= 0.9
