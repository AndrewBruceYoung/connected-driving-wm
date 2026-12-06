"""
connected_agent.py
Runs one episode with the full agent: a request strategy decides who to ask,
the neighbor's answer becomes a message, and the MPC planner drives with it.

Request actions: 0 = no request, 1 = ask A (west road), 2 = ask B (east road),
3 = ask both (only used by the full-communication baseline).

Requests can only be made while the ego is still approaching the intersection,
because that's the only time anything is hidden.

Levels starting with "rule_" (rule_none, rule_semantic, rule_kinematic) use the hand-written
rule-based driver instead of the MPC planner, with the same requests and messages. They show
what the request policy learns when the driver can make direct use of the information.
"""
import numpy as np
import torch

from agent.mpc import MPCPlanner
from agent.rule_based import rule_based_driver
from agent.world_model import WorldModel
from environment.messages import MESSAGE_BITS, fuse_into_observation, make_message, model_inputs, model_message_size
from settings import MPC_HORIZON, MPC_RISK_AVERSION, WM_HIDDEN_SIZE, WM_LATENT_SIZE

SCALE_POS = 100
BOX = 11
NO_REQUEST, ASK_A, ASK_B, ASK_BOTH = 0, 1, 2, 3


def split_level(level):
    """'rule_kinematic' -> ('rule', 'kinematic');  'kinematic' -> ('mpc', 'kinematic')"""
    if level.startswith("rule_"):
        return "rule", level[len("rule_"):]
    return "mpc", level


def load_planner(level, risk_aversion=None):
    """level 'none', 'semantic', 'kinematic', ... -> MPC planner with that level's world model.
    The rule-based levels don't use a world model, so they get None."""
    if split_level(level)[0] == "rule":
        return None
    if risk_aversion is None:
        risk_aversion = MPC_RISK_AVERSION
    model = WorldModel(model_message_size(level), WM_LATENT_SIZE, WM_HIDDEN_SIZE)
    model.load_state_dict(torch.load(f"models/world_model_{level}.pt"))
    return MPCPlanner(model, MPC_HORIZON, risk_aversion)


def can_request(obs):
    """Only while the ego is approaching (its y is above the edge of the intersection box)."""
    return obs[0][2] * SCALE_POS > BOX


def plan_with_request(planner, level, obs, full_obs, request):
    """Build what the world model sees for this request, then plan. Returns (action, predicted return)."""
    model_obs, message = model_inputs(level, obs, full_obs,
                                      ask_a=request in (ASK_A, ASK_BOTH), ask_b=request in (ASK_B, ASK_BOTH))
    return planner.plan(model_obs, message)


def num_answers(request):
    return {NO_REQUEST: 0, ASK_A: 1, ASK_B: 1, ASK_BOTH: 2}[request]


def rule_action(comm_level, obs, full_obs, request):
    """Rule-based driver using what the neighbors said."""
    ask_a, ask_b = request in (ASK_A, ASK_BOTH), request in (ASK_B, ASK_BOTH)
    if comm_level == "kinematic":
        # reported cars are put back into the observation, so the rule sees them like visible cars
        return rule_based_driver(fuse_into_observation(obs, full_obs, ask_a, ask_b))
    if comm_level == "semantic":
        # message = [got_A, car_present_A, arriving_soon_A, got_B, car_present_B, arriving_soon_B]
        message = make_message("semantic", full_obs, ask_a, ask_b)
        return rule_based_driver(obs, warned=bool(message[2] or message[5]))
    return rule_based_driver(obs)  # no communication


def drive(planner, level, obs, full_obs, request):
    """Pick a driving action for this level's driver."""
    driver, comm_level = split_level(level)
    if driver == "rule":
        return rule_action(comm_level, obs, full_obs, request)
    action, _ = plan_with_request(planner, comm_level, obs, full_obs, request)
    return action


def planning_value_request(planner, level, obs, full_obs, cost):
    """Planning-value baseline: ask the neighbor whose answer improves the planned return
    the most, but only if that improvement is bigger than the cost.
    NOTE: this peeks at the answer before deciding, so it is an idealized reference point."""
    _, value_without = plan_with_request(planner, level, obs, full_obs, NO_REQUEST)
    best_request, best_gain = NO_REQUEST, cost
    for request in (ASK_A, ASK_B):
        _, value_with = plan_with_request(planner, level, obs, full_obs, request)
        if value_with - value_without > best_gain:
            best_request, best_gain = request, value_with - value_without
    return best_request


def run_episode(env, planner, level, strategy, seed, cost=0.0, rng=None, q_network=None):
    """strategy: 'none', 'full', 'random', 'planning_value', or 'dqn'.
    Returns a dict of results for this episode."""
    comm_level = split_level(level)[1]
    obs, info = env.reset(seed=seed)
    total_reward, total_reward_default = 0.0, 0.0
    requests, bits, steps = 0, 0, 0
    done = False

    while not done:
        request = NO_REQUEST
        if can_request(obs) and comm_level != "none":
            if strategy == "full":
                request = ASK_BOTH
            elif strategy == "random":
                request = int(rng.integers(1, 3))  # ask a random neighbor
            elif strategy == "planning_value":
                request = planning_value_request(planner, level, obs, info["full_obs"], cost)
            elif strategy == "dqn":
                request = q_network.best_action(obs)

        action = drive(planner, level, obs, info["full_obs"], request)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        total_reward_default += info["reward_default_penalty"]
        requests += num_answers(request)
        bits += num_answers(request) * MESSAGE_BITS[comm_level]
        steps += 1
        done = terminated or truncated

    crashed = bool(info["crashed"])
    arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
    return {
        "seed": seed,
        "return": total_reward,
        "return_default": total_reward_default,
        "return_minus_cost": total_reward - cost * requests,
        "crashed": crashed,
        "arrived": arrived,
        "timeout": not crashed and not arrived,
        "steps": steps,
        "requests": requests,
        "bits": bits,
    }
