import math
from typing import Any, Callable, Dict, Iterable, Tuple, List

import numpy as np


def _as_ordered_action_list(legal_actions: Iterable[Any]) -> List[Any]:

    actions = list(legal_actions)
    return actions


def sample_action_from_inner_stats(
    q_local: Dict[Any, float],
    n_local: Dict[Any, int],
    legal_actions: Iterable[Any],
    *,
    use_q: bool = True,
    use_counts: bool = True,
    rng: np.random.RandomState,
    eps: float = 1e-6,
) -> Tuple[Any, Dict[Any, float]]:
   
    actions = _as_ordered_action_list(legal_actions)
    if len(actions) == 0:
        raise ValueError("sample_action_from_inner_stats: no legal actions provided")

    scores = []
    for a in actions:
        q_val = float(q_local.get(a, 0.0)) if use_q else 0.0
        q_part = max(q_val, 0.0) + eps  
        n_val = int(n_local.get(a, 0)) if use_counts else 0
        n_part = n_val + 1
        scores.append(q_part * n_part)

    total = float(np.sum(scores))
    probs_arr = np.asarray(scores, dtype=float) / total if total > 0.0 else np.full(len(scores), 1.0 / len(scores))

    idx = rng.choice(len(actions), p=probs_arr)
    chosen = actions[idx]

    probs_dict = {a: float(probs_arr[i]) for i, a in enumerate(actions)}
    return chosen, probs_dict


def mcts_uct(
    root_state: Any,
    legal_actions_fn: Callable[[Any], Iterable[Any]],
    successor_fn: Callable[[Any, Any, np.random.RandomState], Any],
    terminal_fn: Callable[[Any], bool],
    reward_fn: Callable[[Any], float],
    *,
    num_simulations: int,
    max_depth: int,
    exploration_c: float,
    rng: np.random.RandomState,
) -> Dict[str, Any]:
   
    N_s: Dict[Any, int] = {}
    N_sa: Dict[Tuple[Any, Any], int] = {}
    Q_sa: Dict[Tuple[Any, Any], float] = {}

    def uct_score(s: Any, a: Any) -> float:
        n_s = N_s.get(s, 0)
        n_sa = N_sa.get((s, a), 0)
        q = Q_sa.get((s, a), 0.0)
        bonus = exploration_c * math.sqrt(math.log(n_s + 1.0) / (n_sa + 1.0))
        return q + bonus

    for _ in range(int(num_simulations)):
        s = root_state
        depth = 0
        path: List[Tuple[Any, Any]] = []  

        while True:
            if terminal_fn(s) or depth >= max_depth:
                break

            actions = _as_ordered_action_list(legal_actions_fn(s))
            if len(actions) == 0:
                break

            unvisited_idx = None
            for i, a in enumerate(actions):
                if (s, a) not in N_sa:
                    unvisited_idx = i
                    break

            if unvisited_idx is not None:
                a_chosen = actions[unvisited_idx]
            else:
                scores = [uct_score(s, a) for a in actions]
                max_val = max(scores)
                best_idx = next(i for i, v in enumerate(scores) if v == max_val)
                a_chosen = actions[best_idx]

            path.append((s, a_chosen))
            N_s[s] = N_s.get(s, 0) + 1
            N_sa[(s, a_chosen)] = N_sa.get((s, a_chosen), 0) + 1

            s = successor_fn(s, a_chosen, rng)
            depth += 1

            if (s, a_chosen) not in Q_sa and N_sa[(path[-1][0], path[-1][1])] == 1:
                Q_sa[(path[-1][0], path[-1][1])] = Q_sa.get((path[-1][0], path[-1][1]), 0.0)
                break

        while (not terminal_fn(s)) and depth < max_depth:
            roll_actions = _as_ordered_action_list(legal_actions_fn(s))
            if len(roll_actions) == 0:
                break
            a_roll = roll_actions[rng.randint(len(roll_actions))]
            s = successor_fn(s, a_roll, rng)
            depth += 1

        R = reward_fn(s) if terminal_fn(s) else 0.0

        for (s_i, a_i) in path:
            key = (s_i, a_i)
            if key not in Q_sa:
                Q_sa[key] = 0.0
            n = N_sa[key]
            Q_sa[key] += (R - Q_sa[key]) / float(n)

    q_root: Dict[Any, float] = {}
    n_root: Dict[Any, int] = {}
    for a in _as_ordered_action_list(legal_actions_fn(root_state)):
        key = (root_state, a)
        if key in N_sa:
            q_root[a] = Q_sa.get(key, 0.0)
            n_root[a] = N_sa[key]

    if len(q_root) == 0:
        best_action = None
    else:
        max_q = max(q_root.values())
        for a in sorted(q_root.keys()):
            if q_root[a] == max_q:
                best_action = a
                break

    return {"q_root": q_root, "n_root": n_root, "best_action": best_action}
