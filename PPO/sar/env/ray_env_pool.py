"""Ray-distributed environment pool for the SAR PPO trainer.

Replaces the in-process sequential env-step loop with N Ray actors, each
holding K env instances.  This unlocks the cluster's CPU budget (e.g. 220
CPUs across 24 nodes) for env stepping while keeping the policy/learner
on the driver — yielding 10-50x SPS speedup for CPU-bound envs like
``NS3GymDetectionEnv``.

Design:
    * One ``EnvWorker`` actor per CPU slot (configurable).  Each worker
      owns ``envs_per_worker`` env instances and steps them sequentially
      inside the actor (no GIL contention because each actor is its own
      process).  Driver dispatches a single batched step RPC per worker
      per rollout step → RPC overhead is amortised across K env steps.
    * Workers also handle auto-reset (and surface ``episode_info`` payloads
      whenever an env terminates) so the driver can log episodes without
      needing to track per-env termination state itself.
    * ``EnvPool`` is a thin facade that aggregates worker results into the
      flat tensors the trainer already consumes (obs, rew, done, info-list).

Determinism:
    Per-worker base seed = ``base_seed + worker_idx * 1000`` and per-env
    offset within the worker — keeps reset seeds non-overlapping across
    the pool so different envs do not synchronise on identical victim
    layouts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _make_env(cfg: Dict[str, Any]):  # local import keeps Ray actor pickle-safe
    from PPO.sar.env.ns3_detection_env import NS3GymDetectionEnv
    return NS3GymDetectionEnv(cfg)


class _LocalWorker:
    """In-process fallback worker used when Ray is unavailable.  Has the
    same step_batch interface as the Ray actor below so the pool code
    can treat both uniformly."""

    def __init__(self, cfg: Dict[str, Any], envs_per_worker: int, base_seed: int, worker_idx: int):
        self.cfg = cfg
        self.k = int(envs_per_worker)
        self.worker_idx = int(worker_idx)
        self.base_seed = int(base_seed)
        self.envs = [_make_env(cfg) for _ in range(self.k)]
        self.obs: List[np.ndarray] = []
        self.ep_returns = [0.0] * self.k
        self.ep_steps = [0] * self.k
        self._reset_counter = 0
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=self._seed_for(i))
            self.obs.append(o)

    def _seed_for(self, env_idx: int) -> int:
        self._reset_counter += 1
        return self.base_seed + self.worker_idx * 1_000_000 + env_idx * 1000 + self._reset_counter

    def step_batch(self, actions: np.ndarray) -> Dict[str, Any]:
        """actions: shape [K, n_drones].  Returns dict with stacked obs/rew/done
        plus list of episode-end infos (only when an env finished)."""
        next_obs = np.empty((self.k, self.obs[0].shape[0]), dtype=np.float32)
        rewards = np.empty(self.k, dtype=np.float32)
        dones = np.empty(self.k, dtype=np.float32)
        episode_payloads: List[Dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            o, r, terminated, truncated, info = env.step(actions[i])
            done = bool(terminated) or bool(truncated)
            self.ep_returns[i] += float(r)
            self.ep_steps[i] += 1
            rewards[i] = float(r)
            # Pass only `terminated` as the bootstrap signal so the value
            # function does NOT zero out on time-cap truncations (correct
            # GAE handling for Gymnasium-style 5-tuple envs).
            dones[i] = 1.0 if terminated else 0.0
            if done:
                episode_payloads.append(
                    {
                        "worker_idx": self.worker_idx,
                        "env_idx": i,
                        "episode_return": self.ep_returns[i],
                        "episode_steps": self.ep_steps[i],
                        "info": _slim_info(info, env),
                    }
                )
                self.ep_returns[i] = 0.0
                self.ep_steps[i] = 0
                o, _ = env.reset(seed=self._seed_for(i))
            next_obs[i] = o
            self.obs[i] = o
        return {
            "obs": next_obs,
            "rewards": rewards,
            "dones": dones,
            "episodes": episode_payloads,
        }

    def get_initial_obs(self) -> np.ndarray:
        return np.stack(self.obs, axis=0).astype(np.float32)

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass

    def collect_step_rows(self) -> Dict[str, Any]:
        """Return accumulated flight_step_rows and lte_step_rows from all envs."""
        flight_rows: List[Dict[str, Any]] = []
        lte_rows: List[Dict[str, Any]] = []
        for env in self.envs:
            flight_rows.extend(env.flight_step_rows)
            lte_rows.extend(env.lte_step_rows)
        return {"flight_rows": flight_rows, "lte_rows": lte_rows}


def _slim_info(info: Dict[str, Any], env) -> Dict[str, Any]:
    """Extract only the episode-summary fields the trainer logs.  Keeps the
    Ray RPC payload small (a few floats vs the raw step info dict which
    may include nested LTE telemetry)."""
    n_v = int(info.get("victims_total", getattr(env, "n_victims", 1)))
    discovered_total = int(info.get("discovered_total", 0))
    lost_total = int(info.get("lost_total", 0))
    return {
        "discovered_total": discovered_total,
        "lost_total": lost_total,
        "victims_total": n_v,
        "discovery_rate": float(discovered_total / max(1, n_v)),
        "loss_rate_victims": float(lost_total / max(1, n_v)),
        "coverage": float(info.get("coverage", 0.0)),
        "terminal_mse": float(info.get("terminal_mse", 0.0)),
        "battery_mean": float(info.get("battery_mean", 0.0)),
        "battery_min": float(info.get("battery_min", 0.0)),
        "drones_dead": int(info.get("drones_dead", 0)),
        "lte_running_mean": dict(info.get("lte_running_mean", {})),
        # TOD / sensor — episode-constant, needed for TOD experiment analysis.
        "time_of_day": float(info.get("time_of_day", 0.5)),
        "day_factor": float(info.get("day_factor", 1.0)),
        "sensor_mode": str(info.get("sensor_mode", "optical")),
        "effective_tp": float(info.get("effective_tp", 0.99)),
        "effective_fp": float(info.get("effective_fp", 0.02)),
    }


def _ray_worker_class():
    import ray

    # Force MKL to use only SSE4.2 instructions — prevents SIGILL on Sandy
    # Bridge / Ivy Bridge nodes that do not support AVX2/AVX-512.
    # MKL_ENABLE_INSTRUCTIONS caps the BLAS kernel tier.
    # MKL_CBWR=COMPATIBLE forces the VML (Vector Math Library) dispatcher
    # onto a CPU-portable path; without it, mkl_vml_kernel_sTanh and similar
    # VML functions can still select Haswell (AVX2) kernels via their own
    # internal probe even when MKL_ENABLE_INSTRUCTIONS is set — causing SIGILL
    # on clusters with mixed CPU generations.
    # Ray cluster workers on remote nodes do NOT inherit the driver's shell
    # environment; all needed vars must appear here in runtime_env.
    _mkl_runtime = {
        "env_vars": {
            "MKL_ENABLE_INSTRUCTIONS": "SSE4_2",
            "MKL_CBWR": "COMPATIBLE",
            "OMP_NUM_THREADS": "1",
        }
    }

    @ray.remote(num_cpus=1, runtime_env=_mkl_runtime)
    class _RayWorker(_LocalWorker):
        pass

    return _RayWorker


class EnvPool:
    """Aggregates a set of worker actors (Ray or local) and exposes a
    vectorised step API matching what the trainer needs.

    Args:
        cfg:        env config dict (passed verbatim to each worker)
        n_workers:  number of worker actors
        envs_per_worker: number of env instances per worker
        base_seed:  base seed; per-worker / per-env seeds derived from it
        use_ray:    when True (default if ray is initialised), spawn Ray
                    actors; otherwise spin up in-process workers (useful
                    for tests / single-machine smoke runs).
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        n_workers: int,
        envs_per_worker: int,
        base_seed: int,
        use_ray: bool = True,
    ):
        self.cfg = cfg
        self.n_workers = int(n_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.total_envs = self.n_workers * self.envs_per_worker
        self.base_seed = int(base_seed)
        self.use_ray = bool(use_ray)
        self._ray = None
        self.workers: List[Any] = []

        if self.use_ray:
            try:
                import ray  # noqa: F401
                self._ray = ray
            except ImportError:
                self.use_ray = False

        # Fault-tolerance bookkeeping — initialised before worker launch so the
        # fault-tolerant init path can mark workers dead during startup.
        self._worker_fail_count = [0] * self.n_workers          # cumulative failures
        self._worker_recent_fails = [0] * self.n_workers        # in trailing window
        self._worker_dead: List[bool] = [False] * self.n_workers
        self._step_counter = 0
        self._RECENT_WINDOW_STEPS = 1000
        self._RECENT_FAIL_THRESHOLD = 5  # >5 failures in 1000 steps → isolate

        if self.use_ray:
            WorkerCls = _ray_worker_class()
            for w in range(self.n_workers):
                self.workers.append(
                    WorkerCls.remote(cfg, envs_per_worker, base_seed, w)
                )
            # Fault-tolerant init: collect initial obs one-by-one so a single
            # dead actor on a bad node does not abort the entire pool startup.
            # Failed workers are marked dead immediately and replaced with
            # zero-obs placeholders — mirrors the mid-step circuit-breaker.
            obs_dim_hint: Optional[int] = None
            init_obs_raw: List[Optional[np.ndarray]] = []
            for w, actor in enumerate(self.workers):
                try:
                    obs = self._ray.get(actor.get_initial_obs.remote(), timeout=30.0)
                    if obs_dim_hint is None:
                        obs_dim_hint = int(obs.shape[1])
                    init_obs_raw.append(obs)
                except Exception as exc:
                    print(
                        f"[ray] worker {w} failed during init ({type(exc).__name__})"
                        f" — marking dead, continuing with zero obs.",
                        flush=True,
                    )
                    self._worker_dead[w] = True
                    self._worker_fail_count[w] += 1
                    try:
                        self._ray.kill(actor, no_restart=True)
                    except Exception:
                        pass
                    init_obs_raw.append(None)
            if obs_dim_hint is None:
                raise RuntimeError(
                    "[EnvPool] All Ray workers failed during init — cannot start training."
                )
            init_obs = [
                obs if obs is not None
                else np.zeros((self.envs_per_worker, obs_dim_hint), dtype=np.float32)
                for obs in init_obs_raw
            ]
        else:
            for w in range(self.n_workers):
                self.workers.append(_LocalWorker(cfg, envs_per_worker, base_seed, w))
            init_obs = [w.get_initial_obs() for w in self.workers]

        # Flat obs buffer in canonical [W*K, D] order matching step output.
        self.last_obs = np.concatenate(init_obs, axis=0)
        self.obs_dim = int(self.last_obs.shape[1])

    # ------------------------------------------------------------------
    def _respawn_worker(self, w: int) -> None:
        """Kill a dead Ray actor and replace it with a fresh one at slot *w*."""
        try:
            self._ray.kill(self.workers[w], no_restart=True)
        except Exception:
            pass
        WorkerCls = _ray_worker_class()
        self.workers[w] = WorkerCls.remote(
            self.cfg, self.envs_per_worker, self.base_seed, w
        )
        print(f"[ray] respawned worker {w}", flush=True)

    def _recover_results(
        self, per_worker: np.ndarray, futures: List[Any]
    ) -> List[Dict[str, Any]]:
        """Collect results one-by-one; on failure respawn the worker and
        return zeros/dones for that slot so training continues uninterrupted.

        Includes a circuit-breaker: workers exceeding _RECENT_FAIL_THRESHOLD
        failures in _RECENT_WINDOW_STEPS are marked dead and skipped (their
        actor is killed; obs returns zeros + done=1 every step thereafter).
        This prevents a wedged compute node from silently degrading SPS and
        corrupting on-policy data with stale rollouts."""
        results: List[Dict[str, Any]] = []
        for w, future in enumerate(futures):
            if self._worker_dead[w]:
                # Already isolated — return inert placeholder, no RPC.
                results.append(self._dead_worker_result())
                continue
            try:
                res = self._ray.get(future, timeout=30.0)
            except Exception as exc:
                self._worker_fail_count[w] += 1
                self._worker_recent_fails[w] += 1
                if self._worker_recent_fails[w] > self._RECENT_FAIL_THRESHOLD:
                    print(
                        f"[ray] CIRCUIT-BREAKER: worker {w} failed "
                        f"{self._worker_recent_fails[w]} times in "
                        f"{self._RECENT_WINDOW_STEPS} steps "
                        f"({type(exc).__name__}) — marking DEAD and excluding.",
                        flush=True,
                    )
                    self._worker_dead[w] = True
                    try:
                        self._ray.kill(self.workers[w], no_restart=True)
                    except Exception:
                        pass
                    results.append(self._dead_worker_result())
                    continue
                print(
                    f"[ray] worker {w} failed during step ({type(exc).__name__}) —"
                    f" respawning [recent_fails={self._worker_recent_fails[w]}/"
                    f"{self._RECENT_FAIL_THRESHOLD}].",
                    flush=True,
                )
                self._respawn_worker(w)
                # Zero-out this step for the failed worker (treated as all done
                # so GAE doesn't propagate corrupted value estimates forward).
                try:
                    init_obs = self._ray.get(
                        self.workers[w].get_initial_obs.remote(), timeout=30.0
                    )
                except Exception:
                    init_obs = np.zeros(
                        (self.envs_per_worker, self.obs_dim), dtype=np.float32
                    )
                res = {
                    "obs": init_obs,
                    "rewards": np.zeros(self.envs_per_worker, dtype=np.float32),
                    "dones": np.ones(self.envs_per_worker, dtype=np.float32),
                    "episodes": [],
                }
            results.append(res)
        return results

    def _dead_worker_result(self) -> Dict[str, Any]:
        """Inert placeholder for an isolated worker — zero obs, done=1."""
        return {
            "obs": np.zeros((self.envs_per_worker, self.obs_dim), dtype=np.float32),
            "rewards": np.zeros(self.envs_per_worker, dtype=np.float32),
            "dones": np.ones(self.envs_per_worker, dtype=np.float32),
            "episodes": [],
        }

    def alive_worker_count(self) -> int:
        """Number of workers still serving real env steps (for telemetry)."""
        return sum(1 for d in self._worker_dead if not d)

    # ------------------------------------------------------------------
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """actions: [W*K, n_drones].  Returns (obs, rewards, dones, episode_infos)."""
        actions = np.asarray(actions)
        per_worker = actions.reshape(self.n_workers, self.envs_per_worker, -1)

        # Decay the recent-failure counter once per window — gives a worker a
        # chance to recover if its failures were transient (GC pause, network
        # blip) rather than chronic.  Done as an absolute reset, not rolling,
        # to keep the bookkeeping cheap and predictable.
        self._step_counter += 1
        if self._step_counter % self._RECENT_WINDOW_STEPS == 0:
            self._worker_recent_fails = [0] * self.n_workers

        if self.use_ray:
            # Only dispatch RPCs to workers we still believe are healthy.
            futures = [
                self.workers[w].step_batch.remote(per_worker[w])
                if not self._worker_dead[w] else None
                for w in range(self.n_workers)
            ]
            live_futures = [f for f in futures if f is not None]
            try:
                # 120-second budget per step: generous for slow NS3 envs but
                # prevents a dead compute node from hanging training forever.
                live_results = self._ray.get(live_futures, timeout=120.0)
                # Stitch results back in original worker order.
                it = iter(live_results)
                results = [
                    self._dead_worker_result() if self._worker_dead[w] else next(it)
                    for w in range(self.n_workers)
                ]
            except self._ray.exceptions.GetTimeoutError:
                print(
                    "[ray] WARNING: step timeout (120 s) — identifying hung"
                    " workers and respawning them.",
                    flush=True,
                )
                results = self._recover_results(per_worker, futures)
            except Exception as exc:
                _ename = type(exc).__name__
                if "ActorDied" in _ename or "RayActorError" in _ename or "ActorUnavailable" in _ename:
                    print(
                        f"[ray] WARNING: actor died during step ({_ename}) — respawning.",
                        flush=True,
                    )
                    results = self._recover_results(per_worker, futures)
                else:
                    raise
        else:
            results = [
                self.workers[w].step_batch(per_worker[w])
                for w in range(self.n_workers)
            ]

        obs = np.empty((self.total_envs, self.obs_dim), dtype=np.float32)
        rewards = np.empty(self.total_envs, dtype=np.float32)
        dones = np.empty(self.total_envs, dtype=np.float32)
        episodes: List[Dict[str, Any]] = []
        for w, res in enumerate(results):
            sl = slice(w * self.envs_per_worker, (w + 1) * self.envs_per_worker)
            obs[sl] = res["obs"]
            rewards[sl] = res["rewards"]
            dones[sl] = res["dones"]
            episodes.extend(res["episodes"])
        self.last_obs = obs
        return obs, rewards, dones, episodes

    def collect_step_rows(self) -> Dict[str, Any]:
        """Retrieve accumulated flight_step_rows and lte_step_rows from all workers."""
        if self.use_ray:
            results = self._ray.get([w.collect_step_rows.remote() for w in self.workers])
        else:
            results = [w.collect_step_rows() for w in self.workers]
        flight_rows: List[Dict[str, Any]] = []
        lte_rows: List[Dict[str, Any]] = []
        for r in results:
            flight_rows.extend(r["flight_rows"])
            lte_rows.extend(r["lte_rows"])
        return {"flight_rows": flight_rows, "lte_rows": lte_rows}

    def close(self) -> None:
        if self.use_ray:
            try:
                for w in self.workers:
                    self._ray.kill(w, no_restart=True)
            except Exception:
                pass
        else:
            for w in self.workers:
                w.close()
