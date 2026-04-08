from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from smart_traffic_env.baseline_agent import heuristic_policy
from smart_traffic_env.graders import grade_all
from smart_traffic_env.server.smart_traffic_env_environment import SmartTrafficEnvironment


def test_reset_returns_expected_shape():
    env = SmartTrafficEnvironment()
    obs = env.reset(seed=5, scenario_id="task_medium")
    assert obs.scenario_id == "task_medium"
    assert len(obs.intersection_ids) == 2
    assert len(obs.phase_one_hot) == 2
    assert obs.total_queue_length >= 0


def test_episode_runs_to_completion():
    env = SmartTrafficEnvironment()
    obs = env.reset(seed=5, scenario_id="task_hard")
    while not obs.done:
        obs = env.step(heuristic_policy(obs))
    assert obs.step_index == obs.max_steps
    assert 0.0 <= obs.score_hint <= 1.0
    assert obs.emergency_vehicles_cleared <= obs.emergency_vehicles_spawned


def test_graders_return_bounded_scores():
    results = grade_all()
    assert set(results.keys()) == {"task_easy", "task_medium", "task_hard"}
    for result in results.values():
        assert 0.0 <= result.score <= 1.0
