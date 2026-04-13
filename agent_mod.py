from __future__ import annotations
from typing import List, Optional
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]


class DQN(nn.Module):
    def __init__(self, in_dim: int = 82, n_actions: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

_model: Optional[DQN] = None
_prev_obs = None
_prev_action = None
_action_queue = deque()
_EPS = 0.02


def one_hot(index, size):
    v = np.zeros(size, dtype=np.float32)
    v[index] = 1.0
    return v

def detect_phase(obs):
    sonar = obs[:16]
    ir = obs[16]
    stuck = obs[17]

    if stuck == 1:
        if ir == 1:
            return 3  # STUCK_ATTACHED
        else:
            return 4  # STUCK_NOT_ATTACHED

    if ir == 1:
        return 2  # ATTACHED

    if np.sum(sonar) > 0:
        return 1  # ALIGN

    return 0  # SEARCH

def build_state(obs, prev_obs, prev_action):
    phase = detect_phase(obs)
    phase_vec = one_hot(phase, 5)

    return np.concatenate([
        obs,
        prev_obs[0],
        prev_obs[1],
        prev_obs[2],
        prev_action,
        phase_vec
    ]).astype(np.float32)

def _load_once():
    global _model
    if _model is not None:
        return

    here = os.path.dirname(__file__)
    wpath = os.path.join(here, "weights.pth")

    if not os.path.exists(wpath):
        raise FileNotFoundError("weights.pth not found next to agent.py")

    model = DQN()
    sd = torch.load(wpath, map_location="cpu")

    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    model.load_state_dict(sd, strict=True)
    model.eval()
    _model = model


@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _prev_obs, _prev_action, _action_queue

    _load_once()

    if _prev_obs is None:
        _prev_obs = [
            np.zeros_like(obs),
            np.zeros_like(obs),
            np.zeros_like(obs)
        ]
        _prev_action = np.zeros(5, dtype=np.float32)

    state = build_state(obs, _prev_obs, _prev_action)

    if len(_action_queue) > 0:
        action = _action_queue.popleft()

    else:
        phase = detect_phase(obs)

        # I have done hard reset in case of stuck
        if phase == 3 or phase == 4:
            if rng.random() < 0.5:
                turn_seq = ["L45"] * 4
            else:
                turn_seq = ["R45"] * 4

            _action_queue.extend(turn_seq + ["FW"])
            action = _action_queue.popleft()

        else:
            # x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            # q = _model(x).squeeze(0).cpu().numpy()
            # action = ACTIONS[int(np.argmax(q))]

            if rng.random() < _EPS:
                action = ACTIONS[int(rng.integers(len(ACTIONS)))]
            else:
                x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                q = _model(x).squeeze(0).detach().cpu().numpy()
                action = ACTIONS[int(np.argmax(q))]

    a_idx = ACTIONS.index(action)

    _prev_obs = [obs] + _prev_obs[:2]
    _prev_action = one_hot(a_idx, 5)

    return action