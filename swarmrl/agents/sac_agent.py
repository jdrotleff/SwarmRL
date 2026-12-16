"""SAC agent with replay-buffer based off-policy updates."""

import typing
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger

from swarmrl.actions.actions import Action
from swarmrl.agents.agent import Agent
from swarmrl.components.colloid import Colloid
from swarmrl.losses.sac_loss import SoftActorCriticLoss
from swarmrl.networks.flax_network import FlaxModel
from swarmrl.observables.observable import Observable
from swarmrl.replay_buffer.replay_buffer import ReplayBuffer
from swarmrl.replay_buffer.sequence import SequenceWindow
from swarmrl.replay_buffer.transition import Transition
from swarmrl.sampling_strategies.gaussian_distribution import soft_clip
from swarmrl.sampling_strategies.sampling_strategy import ContinuousSamplingStrategy
from swarmrl.tasks.task import Task
from swarmrl.utils.storage_utils import (
    AgentStorageConfig,
    AgentTrajectoryStorage,
    TransitionStorageConfig,
    TransitionTrajectoryStorage,
)


@partial(jax.jit, static_argnums=(0, 6, 7))
def _sample_policy_action(
    model,
    params,
    sampling_strategy,
    feature_data,
    network_key,
    sample_key,
    deployment_mode: bool,
    log_std_config: typing.Optional[tuple],
):
    """
    Compiled policy step of ``SACAgent.calc_action``: actor forward pass, the
    optional log_std metrics and action sampling in one XLA program.

    Running these eagerly dispatched every Flax/JAX operation separately, which
    dominated the cost of selecting an action (tens of ms for a small GNN).

    log_std_config is ``(action_dimension, log_std_min, log_std_max, no_squash)``
    when the log_std metrics are wanted, else ``None``.
    """
    logits = model.apply(
        {"params": params},
        rng_key=network_key,
        method=model.actor,
        feature_data=feature_data,
    )
    metrics = {}
    if log_std_config is not None:
        action_dim, log_std_min, log_std_max, no_squash = log_std_config
        # Latest (not averaged) per-step snapshot. Tracks whether the actor's
        # learned std has saturated against log_std_max -- see
        # scripts/studies/probe_actor_log_std.py. Mirrors the sampling
        # strategy's own two-sided softplus soft_clip() onto
        # [log_std_min, log_std_max] (see gaussian_distribution.py) -- must
        # match here or this metric stops reflecting what the actor samples.
        log_std_raw = logits[..., action_dim:]
        if no_squash:
            log_std_squashed = log_std_raw
        else:
            log_std_squashed = soft_clip(log_std_raw, log_std_min, log_std_max)
        metrics = {
            "log_std_mean": jnp.mean(log_std_squashed),
            "log_std_max": jnp.max(log_std_squashed),
            "log_std_raw_mean": jnp.mean(log_std_raw),
            "log_std_raw_abs_max": jnp.max(jnp.abs(log_std_raw)),
        }
    actions, _ = sampling_strategy(
        logits=logits,
        rng_key=sample_key,
        calculate_log_probs=False,
        deployment_mode=deployment_mode,
    )
    return actions, metrics


class SACAgent(Agent):
    """
    Continuous-control SAC agent using a single FlaxModel-managed module.
    Handles off-policy transition storage and JAX-native RNG splitting.

    Each agent instance experience is stored as an individual replay-buffer transition.

    The provided FlaxModel must wrap a user-defined Flax module that exposes
    explicit `actor(...)`, `critic(...)`, and `alpha()` methods, because SAC
    invokes these subpaths separately during action selection, critic updates,
    and temperature updates.
    """

    def __init__(
        self,
        particle_type: int,
        network: FlaxModel,
        task: Task,
        observable: Observable,
        action_mapper: typing.Callable[[np.ndarray], Action | list[Action]],
        loss: SoftActorCriticLoss,
        replay_buffer: ReplayBuffer,
        sampling_strategy: ContinuousSamplingStrategy,
        batch_size: int = 256,
        learning_starts: int = 1000,
        gradient_steps: int = 1,
        sequence_length: int = 1,
        train: bool = True,
        seed: int = 42,
        storage_config: AgentStorageConfig | None = None,
        transition_storage_config: TransitionStorageConfig | None = None,
        training_metrics_enabled: bool = False,
    ):
        """
        Constructor for the soft-actor-critic protocol.

        Parameters
        ----------
        particle_type : int
                Particle ID this RL protocol applies to.
        observable : Observable
                Observable for this particle type and network input
        task : Task
                Task for this particle type to perform.
        action_mapper : Callable
                Maps actions into the needed format.
        loss : Loss (default=SoftActorCriticLoss)
                Loss function to use to update the networks.
        replay_buffer : ReplayBuffer
                Stores the sampled (s,a,r,s') sets for sampling.
        sampling_strategy : ContinuousSamplingStrategy
                Samples actions from the policy output
        batch_size : int
                Number of samples per network update step
        learning_starts : int
                Number of samples to collect before the first update
        gradient_steps : int
                Number of batches drawn per network update call
        train : bool (default=True)
                Flag to indicate if the agent is training.
        seed : int
        storage_config : AgentStorageConfig | None (default=None)
                Optional storage configuration for agent data (log_probs, features...)
                If None, no trajectory data is persisted to file.
        transition_storage_config : TransitionStorageConfig | None (default=None)
                Optional storage configuration for transitions (s,a,r,s') stored in
                the ReplayBuffer. If None, no trajectory data is persisted to file.

        """
        self.particle_type = particle_type
        self.task = task
        self.observable = observable
        self.action_mapper = action_mapper
        self.sampling_strategy = sampling_strategy

        self.network = network
        self.loss = loss
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.gradient_steps = gradient_steps
        if sequence_length <= 0:
            raise ValueError("sequence_length must be > 0")
        self.sequence_length = int(sequence_length)
        self.train = train
        self.training_metrics_enabled = bool(training_metrics_enabled)

        self.transition_storage_config = transition_storage_config
        self.transition_trajectory_storage = None
        if self.transition_storage_config is not None:
            self.transition_trajectory_storage = TransitionTrajectoryStorage(
                particle_type=self.particle_type,
                out_folder=self.transition_storage_config.out_folder,
                preset=self.transition_storage_config.storage_preset,
                stored_attributes=self.transition_storage_config.stored_attributes,
                allow_existing_file=self.transition_storage_config.allow_existing_file,
                write_chunk_size=self.transition_storage_config.write_chunk_size,
            )

        self.storage_config = storage_config
        self.trajectory_storage = None
        if self.storage_config is not None:
            self.trajectory_storage = AgentTrajectoryStorage(
                particle_type=self.particle_type,
                out_folder=self.storage_config.out_folder,
                preset=self.storage_config.storage_preset,
                stored_attributes=self.storage_config.stored_attributes,
                allow_existing_file=self.storage_config.allow_existing_file,
                write_chunk_size=self.storage_config.write_chunk_size,
            )
        self.rng = jax.random.PRNGKey(seed)

        self._step_count = 0
        self._pending_observation = None
        self._pending_action = None
        self._last_reward = 0.0
        self._episode_id = -1
        self._observation_history = SequenceWindow(self.sequence_length)
        self._stream_timesteps = np.zeros(0, dtype=np.int32)
        self._learning_starts_logged = False
        self._reset_episode_metrics()
        self._logged_warmup_start = False
        self._logged_policy_start = False

        self._validate_sac_network_contract()
        if "critic" not in self.network.target_params:
            self.network.target_params["critic"] = jax.tree_util.tree_map(
                lambda x: x, self.network.model_state.params
            )

    def __name__(self) -> str:
        return "SACAgent"

    def _validate_sac_network_contract(self):
        """
        Validate that the wrapped Flax module exposes the SAC method contract.
        SAC does not use a single __call__ path. It must be able to invoke the
        policy, twin critic, and temperature separately from one shared module.
        """
        if not isinstance(self.network, FlaxModel):
            raise TypeError("SACAgent requires a FlaxModel network.")

        required_methods = ("actor", "critic", "alpha")
        for method_name in required_methods:
            if not hasattr(self.network.model, method_name):
                raise ValueError(
                    f"SAC requires the Flax module to define '{method_name}(...)'."
                )

    def reset_agent(self, colloids: list[Colloid]):
        """Resets the observable, tasks, and clears the pending step memory."""
        self.observable.initialize(colloids)
        self.task.initialize(colloids)
        self._pending_observation = None
        self._pending_action = None
        self._episode_id += 1
        self._observation_history.reset(len(colloids))
        self._stream_timesteps = np.zeros(len(colloids), dtype=np.int32)
        self.kill_switch = False
        self._reset_episode_metrics()

    def _reset_episode_metrics(self):
        if not self.training_metrics_enabled:
            return
        self._last_update_metrics = {
            "critic_loss": None,
            "actor_loss": None,
            "temperature_loss": None,
            "alpha": None,
            "q1_mean": None,
            "log_std_mean": None,
            "log_std_max": None,
            "log_std_raw_mean": None,
            "log_std_raw_abs_max": None,
        }

    def consume_episode_metrics(self) -> dict[str, float | int | None]:
        """Return and reset the lightweight episode metrics collected so far."""
        if not self.training_metrics_enabled:
            return {}
        metrics: dict[str, float | int | None] = {}
        metrics.update(self._last_update_metrics)
        self._reset_episode_metrics()
        return metrics

    def calc_action(self, colloids: list[Colloid]) -> list[Action]:
        """
        Computes the current state, samples new actions per decision instance,
        actions, and stages the transition batch.
        """
        # 1. Get current state (s_t)
        current_obs = np.asarray(self.observable.compute_observable(colloids))
        if current_obs.ndim == 1:
            current_obs = current_obs[None, :]
        elif current_obs.ndim != 2:
            raise ValueError(
                "SACAgent expects observable arrays with "
                "shape (n_instances, n_features)."
            )

        # 2. Sample new action (a_t)
        self.rng, network_key, sample_key, warmup_key = jax.random.split(
            self.rng, num=4
        )
        network_observations = current_obs
        if self.sequence_length > 1:
            network_observations = self._observation_history.append(current_obs)
        state_inputs = {"feature_data": jnp.asarray(network_observations)}
        n_instances = int(current_obs.shape[0])

        if self._step_count < self.learning_starts:
            # Use uniform random actions during the learning_starts warm-up.
            if not self._logged_warmup_start:
                logger.info(
                    "SAC warm-up active for the first {} action selections.",
                    self.learning_starts,
                )
                self._logged_warmup_start = True
            action_dim = self.sampling_strategy.action_dimension
            action_limits = getattr(self.sampling_strategy, "action_limits", None)
            if action_limits is None:
                minval = -1.0
                maxval = 1.0
            else:
                action_limits = jnp.asarray(action_limits)
                minval = action_limits[:, 0]
                maxval = action_limits[:, 1]
            actions_jax = jax.random.uniform(
                warmup_key,
                shape=(n_instances, action_dim),
                minval=minval,
                maxval=maxval,
            )
        else:
            if not self._logged_policy_start:
                logger.info(
                    f"SAC warm-up finished at step {self._step_count}."
                    "Using policy network actions now.",
                )
                self._logged_policy_start = True
            log_std_config = None
            if self.training_metrics_enabled:
                action_dim = getattr(self.sampling_strategy, "action_dimension", None)
                log_std_min = getattr(self.sampling_strategy, "log_std_min", None)
                log_std_max = getattr(self.sampling_strategy, "log_std_max", None)
                if (
                    action_dim is not None
                    and log_std_min is not None
                    and log_std_max is not None
                ):
                    log_std_config = (
                        int(action_dim),
                        float(log_std_min),
                        float(log_std_max),
                        bool(
                            getattr(self.sampling_strategy, "log_std_no_squash", False)
                        ),
                    )
            actions_jax, log_std_metrics = _sample_policy_action(
                self.network.model,
                self.network.model_state.params,
                self.sampling_strategy,
                state_inputs["feature_data"],
                network_key,
                sample_key,
                not self.train,
                log_std_config,
            )
            if log_std_metrics:
                self._last_update_metrics.update({
                    key: float(value)
                    for key, value in jax.device_get(log_std_metrics).items()
                })

        action_np = np.asarray(jax.device_get(actions_jax))
        if action_np.ndim == 1:
            action_np = action_np[None, :]
        # 3. Stage (s_t, a_t); reward and next state are attached in calc_reward().
        self._pending_observation = current_obs
        self._pending_action = action_np
        self._step_count += 1

        chosen_actions = []
        for instance_action in action_np:
            mapped_action = self.action_mapper(instance_action)
            if isinstance(mapped_action, list):
                chosen_actions.extend(mapped_action)
            else:
                chosen_actions.append(mapped_action)
        return chosen_actions

    def calc_reward(
        self, colloids: list[Colloid], external_reward: float = 0.0
    ) -> float:
        """
        Computes post-step rewards and closes one replay transition per instance.

        Returns the mean reward across instances as a reporting summary only.
        SAC training uses the per-transition rewards written into the replay
        buffer below, not this aggregated return value.
        """
        rewards = np.asarray(self.task(colloids) + external_reward)
        if rewards.ndim == 0:
            rewards = rewards[None]
        terminated = float(self.task.kill_switch)
        truncated = float(getattr(self.task, "truncated", False))
        self.kill_switch = bool(self.task.kill_switch or truncated)

        # We might cache the next observation as well to reuse for next calc_action
        next_observation = np.asarray(self.observable.compute_observable(colloids))
        if next_observation.ndim == 1:
            next_observation = next_observation[None, :]
        elif next_observation.ndim != 2:
            raise ValueError(
                "SACAgent expects observable arrays with "
                "shape (n_instances, n_features)."
            )

        if (
            self.train
            and self._pending_observation is not None
            and self._pending_action is not None
        ):
            n_instances = int(self._pending_observation.shape[0])
            if rewards.shape[0] != n_instances:
                raise ValueError("Reward array length must match n_instances.")
            if next_observation.shape[0] != n_instances:
                raise ValueError("Next-observation batch size must match n_instances.")
            if self._pending_action.shape[0] != n_instances:
                raise ValueError("Pending action batch size must match n_isntances.")

            for idx in range(n_instances):
                transition = Transition(
                    observation=self._pending_observation[idx],
                    action=self._pending_action[idx],
                    reward=float(rewards[idx]),
                    next_observation=next_observation[idx],
                    terminated=terminated,
                    truncated=truncated,
                    stream_id=idx,
                    episode_id=self._episode_id,
                    timestep=int(self._stream_timesteps[idx]),
                )
                self.replay_buffer.add(transition)
                self._stream_timesteps[idx] += 1
                if self.transition_trajectory_storage is not None:
                    self.transition_trajectory_storage.write(transition)

        self._pending_observation = None
        self._pending_action = None

        # For logging purposes
        self._last_reward = float(np.mean(rewards))
        return self._last_reward

    def update_agent(self) -> tuple[float, bool]:
        """
        Samples from the ReplayBuffer and triggers the compiled Loss/Update step.
        """
        killed = self.kill_switch

        if (
            not self.train
            or self._step_count < self.learning_starts
            or not self.replay_buffer.can_sample_for_training(
                self.batch_size, self.sequence_length
            )
        ):
            return self._last_reward, killed

        if not self._learning_starts_logged:
            logger.info(
                f"Learning starts at step {self._step_count} "
                f"(learning_starts={self.learning_starts}).",
            )
            self._learning_starts_logged = True

        for _ in range(self.gradient_steps):
            # 1. Sample Replay buffer
            batch = self.replay_buffer.sample_for_training(
                self.batch_size, self.sequence_length
            )

            # 2. Inject fresh RNG keys into batch payload
            self.rng, actor_rng, next_actor_rng = jax.random.split(self.rng, num=3)
            batch["actor_rng"] = actor_rng
            batch["next_actor_rng"] = next_actor_rng

            # 3. Compute loss and immediately apply updates
            metrics = self.loss.compute_loss(self.network, batch)
            logger.debug(metrics)

        if self.training_metrics_enabled:
            # Only the last step's metrics survive the loop, so they are read
            # back from the device once per update instead of once per step.
            # Merge, not replace: calc_action() stashes log_std_mean/max into
            # this same dict on every action selection, and a plain
            # reassignment here would silently wipe those out again before
            # the episode ends.
            self._last_update_metrics.update({
                key: float(np.asarray(value))
                for key, value in jax.device_get(metrics).items()
                if np.asarray(value).ndim == 0
            })

        return self._last_reward, killed

    def finalize(self) -> None:
        """Finalize any configured agent and transition trajectory storages."""
        super().finalize()
        if self.transition_trajectory_storage is not None:
            self.transition_trajectory_storage.finalize()

    def initalize_network(self):
        if hasattr(self.network, "reinitialize_network"):
            self.network.reinitialize_network()

    def save_agent(self, directory: str):
        self.network.export_model(
            filename=f"{self.__name__()}_{self.particle_type}",
            directory=directory,
        )

    def restore_agent(self, directory: str):
        self.network.restore_model_state(
            filename=f"{self.__name__()}_{self.particle_type}",
            directory=directory,
        )
