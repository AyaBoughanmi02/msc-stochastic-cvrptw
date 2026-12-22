"""Encoding each instance once (M0) computes the same rollout as encoding every POMO copy.

The per-instance path must give the same actions, log-probabilities, costs and gradients
as the per-copy path, in training mode (BatchNorm batch statistics) and in eval mode.
"""

from __future__ import annotations

import copy

import torch

from src.data.cvrptw_generator import generate_cvrptw
from src.data.simulator import SimulatorConfig
from src.models.factory import build_cvrptw_gateonly_policy, build_cvrptw_meanonly_policy
from src.train.pomo import build_starts
from src.train.pomo_stoch import build_stoch_env

N_CUSTOMERS = 8
BATCH = 4


def _env(reward_mode: str = "hybrid"):
    data = generate_cvrptw(BATCH, N_CUSTOMERS, 20, seed=0)
    cfg = SimulatorConfig(beta_var=0.6, eta=0.6, omega=1.0)
    env = build_stoch_env(data, cfg, N_CUSTOMERS, 2.0,
                          generator=torch.Generator().manual_seed(0),
                          reward_mode=reward_mode)
    return env, build_starts(BATCH, N_CUSTOMERS, data.coords.device)


def _pair() -> tuple[torch.nn.Module, torch.nn.Module]:
    """The same M0 weights twice: per-instance encoding on, and off."""
    torch.manual_seed(0)
    fast = build_cvrptw_meanonly_policy()
    with torch.no_grad():
        fast.decoder.w_edge.weight.normal_()          # non-trivial, as after training
    slow = copy.deepcopy(fast)
    slow.encode_per_instance = False
    return fast, slow


def test_fast_path_is_taken_for_pomo_layout() -> None:
    fast, slow = _pair()
    env, _ = _env()
    rows = fast._unique_rows(env)
    assert rows is not None and rows.tolist() == [0, 8, 16, 24]
    assert slow._unique_rows(env) is None


def test_train_mode_same_rollout_and_gradients() -> None:
    fast, slow = _pair()
    fast.train()
    slow.train()
    out = {}
    for name, policy in (("fast", fast), ("slow", slow)):
        env, starts = _env()
        actions, sum_logp, cost = policy(env, "greedy", starts)
        sum_logp.sum().backward()
        grads = {k: p.grad.clone() for k, p in policy.named_parameters()
                 if p.grad is not None}
        out[name] = (actions, sum_logp.detach(), cost, grads)
    a_f, lp_f, c_f, g_f = out["fast"]
    a_s, lp_s, c_s, g_s = out["slow"]
    assert torch.equal(a_f, a_s)
    assert torch.equal(c_f, c_s)
    assert torch.allclose(lp_f, lp_s, rtol=1e-5, atol=1e-5)
    assert set(g_f) == set(g_s)
    # Compared as one vector: the biases just before a BatchNorm have a true gradient
    # of zero, so per-tensor relative errors there measure rounding noise only.
    v_f = torch.cat([g_f[k].flatten() for k in sorted(g_f)])
    v_s = torch.cat([g_s[k].flatten() for k in sorted(g_s)])
    assert (v_f - v_s).norm() <= 1e-4 * v_s.norm()


def test_train_mode_batchnorm_running_stats() -> None:
    """Running means match; running variances differ only by the unbiased correction."""
    fast, slow = _pair()
    fast.train()
    slow.train()
    for policy in (fast, slow):
        env, starts = _env()
        with torch.no_grad():
            policy(env, "greedy", starts)
    bf = {k: v for k, v in fast.state_dict().items() if "running_mean" in k}
    bs = slow.state_dict()
    for key, value in bf.items():
        assert torch.allclose(value, bs[key], rtol=1e-5, atol=1e-6), key
        var_key = key.replace("running_mean", "running_var")
        assert torch.allclose(fast.state_dict()[var_key], bs[var_key],
                              rtol=2e-2, atol=1e-6), var_key


def test_eval_mode_same_actions_and_cost() -> None:
    fast, slow = _pair()
    fast.eval()
    slow.eval()
    results = []
    for policy in (fast, slow):
        env, starts = _env()
        with torch.no_grad():
            results.append(policy(env, "greedy", starts))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][2], results[1][2])
    assert torch.allclose(results[0][1], results[1][1], rtol=1e-5, atol=1e-5)


def test_falls_back_when_copies_differ() -> None:
    fast, _ = _pair()
    env, _ = _env()
    env.coords = env.coords.clone()
    env.coords[1, 1, 0] += 0.01                       # second copy of instance 0 differs
    assert fast._unique_rows(env) is None


def test_other_variants_keep_the_old_path() -> None:
    env, _ = _env()
    assert build_cvrptw_gateonly_policy()._unique_rows(env) is None