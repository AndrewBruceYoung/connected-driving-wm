"""
train_world_model.py
Train one world model per communication level on data/world_model_data.npz.

The model is trained the same way the planner uses it: start from one real
observation, give it a message on the first step only, then let it imagine
WM_HORIZON steps ahead using the actions that were really taken. At every
imagined step we compare its predictions with what really happened.

For every starting step we pretend the ego made a random request (none, ask A,
ask B, or both) and build that message from the saved full observation, so the
model learns what the world looks like with and without each neighbor's info.

The "full" level reuses the kinematic model (it is kinematic from both neighbors).

Uses every data/world_model_data*.npz file: the first batch, any extra batches
(collect_data --batch 2, 3, ...), and the planner-driven data (collect_mpc_data).

Run from the repo folder:
    uv run python -m scripts.train_world_model                       (every level in WM_LEVELS)
    uv run python -m scripts.train_world_model --levels lidar grid   (only these levels; the
                                                                      other models are left alone)
"""
import argparse
import glob
import time

import numpy as np
import torch
import torch.nn as nn

from agent.world_model import WorldModel
from environment.blocked_view import COLLISION_PENALTY
from environment.messages import model_inputs, model_message_size
from settings import (WM_BATCH_SIZE, WM_CRASH_WEIGHT, WM_EPOCHS, WM_HIDDEN_SIZE, WM_HORIZON,
                      WM_LATENT_SIZE, WM_LEARNING_RATE, WM_LEVELS, WM_SEED)

H = WM_HORIZON

# ---------------------------------------------------------------
# Load the data and line up H-step sequences
# ---------------------------------------------------------------
data_files = sorted(glob.glob("data/world_model_data*.npz"))
loaded = [np.load(f) for f in data_files]
data = {key: np.concatenate([d[key] for d in loaded]) for key in loaded[0].files}
# episode numbers repeat across files, so tag each step with its file too
data["driver"] = np.concatenate([[f"{i}_{d}" for d in l["driver"]] for i, l in enumerate(loaded)])
print("Training on:", ", ".join(data_files))
N = len(data["action"])
obs = data["obs"].reshape(N, -1).astype(np.float32)
next_obs = data["next_obs"].reshape(N, -1).astype(np.float32)
full_obs = data["full_obs"]
actions = data["action"].astype(np.int64)
crashed = data["crashed"].astype(np.float32)
# reward without the crash penalty (the crash part is learned by the crash head)
rewards = (data["reward"] - COLLISION_PENALTY * data["crashed"]).astype(np.float32)
episode_id = np.array([f"{d}_{e}" for d, e in zip(data["driver"], data["episode"])])

# seq[i, k] = index of the k-th step after starting at step i
seq = np.minimum(np.arange(N)[:, None] + np.arange(H)[None, :], N - 1)
# valid[i, k] = that step is still in the same episode
valid = (episode_id[seq] == episode_id[:, None]).astype(np.float32)

# Hold out 10% of the episodes (not single steps) to check the model on data it never trained on
rng = np.random.default_rng(WM_SEED)
unique_episodes = np.unique(episode_id)
val_episodes = set(rng.choice(unique_episodes, size=len(unique_episodes) // 10, replace=False))
is_val = np.array([e in val_episodes for e in episode_id])
train_idx = np.where(~is_val)[0]
val_idx = np.where(is_val)[0]
print(f"{len(train_idx)} training starts, {len(val_idx)} validation starts, horizon {H}")

# Steps where at least one car was hidden (that's where messages should matter)
had_hidden = data["obs"][:, :, 0].sum(axis=1) < data["full_obs"][:, :, 0].sum(axis=1)
# Did a crash happen within the next H steps?
crash_ahead = (crashed[seq] * valid).max(axis=1) > 0


def build_inputs(level, requests):
    """requests: array of 0 = none, 1 = ask A, 2 = ask B, 3 = both.
    Returns the starting observations and messages the model sees for those requests."""
    start_obs = np.zeros_like(obs)
    messages = np.zeros((len(requests), model_message_size(level)), dtype=np.float32)
    for i, request in enumerate(requests):
        o, m = model_inputs(level, data["obs"][i], full_obs[i], ask_a=request in (1, 3), ask_b=request in (2, 3))
        start_obs[i] = o.reshape(-1)
        messages[i] = m
    return start_obs, messages


def rollout(model, idx, inputs):
    """Imagine H steps from each start in idx. Returns the three losses and the
    predicted chance of crashing at some point in the H steps."""
    start_obs, messages = inputs
    o = torch.from_numpy(start_obs[idx])
    m = torch.from_numpy(messages[idx])
    s = seq[idx]
    v = torch.from_numpy(valid[idx])

    z = model.encode(o)
    no_message = torch.zeros_like(m)
    obs_loss, reward_loss, crash_loss = 0, 0, 0
    survive = torch.ones(len(idx))

    for k in range(H):
        a = torch.from_numpy(actions[s[:, k]])
        r = torch.from_numpy(rewards[s[:, k]])
        c = torch.from_numpy(crashed[s[:, k]])
        o_next = torch.from_numpy(next_obs[s[:, k]])
        mask = v[:, k]

        z, r_pred, crash_logit = model.step(z, a, m if k == 0 else no_message)

        obs_err = ((model.decode(z) - o_next) ** 2).mean(dim=1)
        reward_err = (r_pred - r) ** 2
        crash_err = nn.functional.binary_cross_entropy_with_logits(
            crash_logit, c, pos_weight=torch.tensor(WM_CRASH_WEIGHT), reduction="none")

        obs_loss = obs_loss + (obs_err * mask).sum() / mask.sum()
        reward_loss = reward_loss + (reward_err * mask).sum() / mask.sum()
        crash_loss = crash_loss + (crash_err * mask).sum() / mask.sum()
        survive = survive * (1 - torch.sigmoid(crash_logit) * mask)

    crash_prob = (1 - survive).detach().numpy()
    return obs_loss / H, reward_loss / H, crash_loss / H, crash_prob


def auc(labels, scores):
    """Area under the ROC curve: chance a random crash case scores higher than a random safe one."""
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return ((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def train(level):
    torch.manual_seed(WM_SEED)
    level_rng = np.random.default_rng(WM_SEED)

    # one random request per starting step (fixed for the whole training run)
    requests = level_rng.integers(0, 4, size=N)
    if level == "none":
        requests[:] = 0
    inputs = build_inputs(level, requests)

    model = WorldModel(model_message_size(level), WM_LATENT_SIZE, WM_HIDDEN_SIZE)
    optimizer = torch.optim.Adam(model.parameters(), lr=WM_LEARNING_RATE)

    for epoch in range(WM_EPOCHS):
        shuffled = level_rng.permutation(train_idx)
        for start in range(0, len(shuffled), WM_BATCH_SIZE):
            batch = shuffled[start:start + WM_BATCH_SIZE]
            obs_loss, reward_loss, crash_loss, _ = rollout(model, batch, inputs)
            loss = obs_loss + reward_loss + crash_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                obs_l, rew_l, crash_l, _ = rollout(model, val_idx, inputs)
            print(f"  [{level}] epoch {epoch + 1}: val obs loss {obs_l:.4f}, "
                  f"reward loss {rew_l:.4f}, crash loss {crash_l:.4f}")

    torch.save(model.state_dict(), f"models/world_model_{level}.pt")

    # How well does it predict "a crash is coming in the next H steps"?
    with torch.no_grad():
        _, rew_l, _, crash_prob = rollout(model, val_idx, inputs)
    result = {"level": level, "reward_mse": float(rew_l),
              "crash_auc": auc(crash_ahead[val_idx], crash_prob)}

    # Does the message help? Same starts (with hidden cars and a request), with vs without the message
    if level != "none":
        test = val_idx[had_hidden[val_idx] & (requests[val_idx] > 0)]
        no_request = build_inputs(level, np.zeros(N, dtype=int))
        with torch.no_grad():
            _, _, _, p_with = rollout(model, test, inputs)
            _, _, _, p_without = rollout(model, test, no_request)
        result["auc_with_msg"] = auc(crash_ahead[test], p_with)
        result["auc_without_msg"] = auc(crash_ahead[test], p_without)
        result["n_test"] = len(test)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", nargs="+", default=WM_LEVELS, choices=WM_LEVELS)
    args = parser.parse_args()

    start = time.time()
    results = [train(level) for level in args.levels]
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes")
    print("Crash AUC = how well the model ranks 'crash in the next 5 steps' above 'no crash' "
          "(0.5 = guessing, 1.0 = perfect)")
    for r in results:
        line = f"{r['level']:>10}: reward MSE {r['reward_mse']:.4f} | crash AUC {r['crash_auc']:.3f}"
        if "auc_with_msg" in r:
            line += (f" | when cars are hidden: AUC {r['auc_with_msg']:.3f} with message vs "
                     f"{r['auc_without_msg']:.3f} without ({r['n_test']} starts)")
        print(line)
    print("Models saved to models/world_model_<level>.pt")
