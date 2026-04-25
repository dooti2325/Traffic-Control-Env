from fastapi.testclient import TestClient

from api import app
from baseline import baseline_policy
from env import IndianTrafficEnv
from models import TrafficAction


def dump_model(model):
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def rollout(seed):
    env = IndianTrafficEnv(task_id="single_intersection")
    states = [dump_model(env.reset(seed=seed))]
    rewards = []
    for _ in range(12):
        state, reward, done, info = env.step(baseline_policy(env.get_state()))
        states.append(dump_model(state))
        rewards.append((reward, done, info["queue_length"], info["vehicles_cleared"]))
        if done:
            break
    return states, rewards


def test_environment_smoke_step():
    env = IndianTrafficEnv()
    state = env.reset(seed=123)
    assert state.tick == 0
    next_state, reward, done, info = env.step(TrafficAction.NS_GREEN)
    assert next_state.tick == 1
    assert 0.0 <= reward <= 1.0
    assert isinstance(done, bool)
    assert "vehicles_cleared" in info


def test_deterministic_reproducibility():
    states_a, rewards_a = rollout(99)
    states_b, rewards_b = rollout(99)
    assert states_a == states_b
    assert rewards_a == rewards_b


def test_api_validation():
    client = TestClient(app)
    empty_reset = client.post("/reset", json={})
    assert empty_reset.status_code == 200

    response = client.post("/reset", json={"seed": 7, "task_id": "rush_hour"})
    assert response.status_code == 200
    assert response.json()["tick"] == 0

    step = client.post("/step", json={"action": "EW_GREEN"})
    assert step.status_code == 200
    assert 0.0 <= step.json()["reward"] <= 1.0

    tasks = client.get("/tasks")
    assert tasks.status_code == 200
    assert len(tasks.json()) >= 3

    grader = client.post("/grader", json={"task_id": "single_intersection", "seed": 7, "max_steps": 10})
    assert grader.status_code == 200
    assert 0.0 <= grader.json()["score"] <= 1.0
