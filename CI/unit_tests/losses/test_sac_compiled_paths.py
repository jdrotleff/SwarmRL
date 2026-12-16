"""The compiled SAC paths give the same numbers as the eager code they replace.

- SoftActorCriticLoss.compute_loss now runs gradients, optimizer step and Polyak
  update as one jitted program (_sac_train_step).
- SACAgent.calc_action now runs actor forward, log_std metrics and sampling as
  one jitted program (_sample_policy_action).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_sac_loss import build_episode_data, build_sac_network

from swarmrl.agents.sac_agent import _sample_policy_action
from swarmrl.losses.sac_loss import (
    SoftActorCriticLoss,
    _apply_polyak_update,
    get_sac_grads,
)
from swarmrl.sampling_strategies import ContinuousGaussianDistribution
from swarmrl.sampling_strategies.gaussian_distribution import soft_clip


def _assert_trees_close(a, b, rtol=1e-5, atol=1e-6):
    flat_a, tree_a = jax.tree_util.tree_flatten(a)
    flat_b, tree_b = jax.tree_util.tree_flatten(b)
    assert tree_a == tree_b
    for x, y in zip(flat_a, flat_b):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol)


def _eager_reference_step(loss_fn, network, batch):
    """The pre-fusion compute_loss: jitted grads, eager optimizer step, Polyak."""
    (_, metrics), grads = get_sac_grads(
        network.model_state.params,
        network.model,
        network.target_params["critic"],
        loss_fn.value_function.__call__,
        loss_fn.sampling_strategy,
        loss_fn.target_entropy,
        batch,
    )
    network.model_state = network.model_state.apply_gradients(grads=grads)
    network.target_params["critic"] = _apply_polyak_update(
        network.model_state.params, network.target_params["critic"], loss_fn.polyak_tau
    )
    return metrics


@pytest.mark.parametrize("target_entropy", [-2.0, None])
def test_fused_train_step_matches_separate_steps(target_entropy):
    loss_fn = SoftActorCriticLoss(
        target_entropy=target_entropy,
        sampling_strategy=ContinuousGaussianDistribution.create(action_dimension=2),
        polyak_tau=0.05,
    )
    fused = build_sac_network()
    reference = build_sac_network()
    # build_sac_network draws its own initial weights: start both from one state.
    # JAX arrays are immutable and every update creates new ones, so sharing is safe.
    reference.model_state = fused.model_state
    reference.target_params["critic"] = fused.target_params["critic"]
    _assert_trees_close(
        fused.model_state.params, reference.model_state.params, rtol=0, atol=0
    )

    for step in range(25):
        batch = build_episode_data(8, seed=step)
        batch["observation"] = batch["observation"] * (1.0 + 0.1 * step)
        fused_metrics = loss_fn.compute_loss(fused, batch)
        reference_metrics = _eager_reference_step(loss_fn, reference, batch)

    assert fused.model_state.step == reference.model_state.step == 25
    _assert_trees_close(fused.model_state.params, reference.model_state.params)
    _assert_trees_close(fused.model_state.opt_state, reference.model_state.opt_state)
    _assert_trees_close(
        fused.target_params["critic"], reference.target_params["critic"]
    )
    _assert_trees_close(fused_metrics, reference_metrics)


@pytest.mark.parametrize("deployment_mode", [False, True])
@pytest.mark.parametrize("with_metrics", [False, True])
def test_compiled_policy_action_matches_eager(deployment_mode, with_metrics):
    network = build_sac_network(seed=5)
    strategy = ContinuousGaussianDistribution.create(action_dimension=2)
    features = jnp.linspace(-1.0, 1.0, 3)[None, :]
    network_key, sample_key = jax.random.split(jax.random.PRNGKey(9))
    config = None
    if with_metrics:
        config = (2, float(strategy.log_std_min), float(strategy.log_std_max), False)

    actions, metrics = _sample_policy_action(
        network.model,
        network.model_state.params,
        strategy,
        features,
        network_key,
        sample_key,
        deployment_mode,
        config,
    )

    # Eager reference, as calc_action computed it before.
    logits = network.model.apply(
        {"params": network.model_state.params},
        rng_key=network_key,
        method=network.model.actor,
        feature_data=features,
    )
    expected, _ = strategy(
        logits=logits,
        rng_key=sample_key,
        calculate_log_probs=False,
        deployment_mode=deployment_mode,
    )
    np.testing.assert_allclose(
        np.asarray(actions), np.asarray(expected), rtol=1e-5, atol=1e-6
    )
    if not with_metrics:
        assert metrics == {}
        return
    log_std_raw = logits[..., 2:]
    squashed = soft_clip(log_std_raw, strategy.log_std_min, strategy.log_std_max)
    expected_metrics = {
        "log_std_mean": jnp.mean(squashed),
        "log_std_max": jnp.max(squashed),
        "log_std_raw_mean": jnp.mean(log_std_raw),
        "log_std_raw_abs_max": jnp.max(jnp.abs(log_std_raw)),
    }
    _assert_trees_close(metrics, expected_metrics)
