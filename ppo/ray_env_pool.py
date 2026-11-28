"""Ray-distributed environment pool for the SAR PPO trainer.

Replaces the in-process sequential env-step loop with N Ray actors, each
holding K env instances.  This unlocks the cluster's CPU budget (e.g. 220
CPUs across 24 nodes) for env stepping while keeping the policy/learner
on the driver — yielding 10-50x SPS speedup for CPU-bound envs like
``AnalyticalDetectionEnv``.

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

import hashlib
import socket
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from env.deconflict import FleetGeometry, layer_columns, layer_enabled, picking_from_env

# Source files whose content defines what a worker's env does. Every node
# runs its own checkout (cluster/sync_repo.sh), so a node that missed a sync
# would otherwise train silently on old env code; with these hashed into the
# config, such a worker refuses to start and the pool's normal exclusion
# drops it.
_FINGERPRINT_FILES = (
    "env/analytical_env.py", "env/deconflict.py", "env/detection_core.py", "env/domain_randomization.py", "env/terrain.py",
    "env/lanes.py", "env/victim_mobility.py", "env/lte_link.py", "env/godot_flight.py", "env/ns3_live.py",
    "env/v7_link.py", "env/v7_sensing.py", "simulation/ns3/v7_lte.cc", "ppo/study_v7.py",
    "simulation/godot/scripts/Quadrotor.cs", "simulation/godot/scripts/FlightBridge.cs", "simulation/ns3/p2_lte.cc",
    "ppo/config.py", "ppo/curriculum.py", "ppo/ray_env_pool.py",
    # what an evaluation runs on a node: the baselines (a node on old code would fly the OLD lawnmower and report it as the new one)
    "ppo/eval_sar.py", "ppo/train_sar.py", "ppo/study.py",
    # the central configuration (code in settings/, data in config/): a node that missed the sync would build a different world than the driver
    "settings/__init__.py", "settings/schema.py", "settings/loader.py", "config/paper3.toml",
)


# data the environment reads when a configuration asks for it: hashed when present (a worker with another link trace bank would train on another link)
_FINGERPRINT_OPTIONAL = ("data/ns3/calibration.json", "data/ns3/n3/meta.json", "data/ns3/n6/meta.json",
                         # the BUILT Godot airframe the study flies (synced from the head, not rebuilt per node): a node with the new FlightBridge.cs but an
                         # old assembly would fly the 2026-11-26 colliding airframe and still match a source-only fingerprint
                         "simulation/godot/.godot/mono/temp/bin/Debug/P3Flight.dll",
                         # v7: the calibration, the banks' manifest (every bank file's sha256) and the detection curve the sensing reads
                         "data/v7/calibration.json", "data/v7/bank/MANIFEST.json", "data/v7/detection_curve.json")


def code_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for rel in _FINGERPRINT_FILES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    for rel in _FINGERPRINT_OPTIONAL:
        if (root / rel).is_file():
            h.update(rel.encode())
            h.update((root / rel).read_bytes())
    return h.hexdigest()[:16]


class RayHeadDisconnected(RuntimeError):
    """Raised by EnvPool.step() when the DRIVER's own connection to the Ray
    cluster is lost (head/local-raylet death, network partition) rather than
    a single worker actor dying. Individual-worker respawn cannot recover
    from this -- every actor handle in the pool is stale -- so the caller
    (train_sar.py's rollout loop) must rebuild the whole EnvPool against a
    fresh ray.init() session. Distinguished from ordinary worker-death
    exceptions (still handled by the existing per-worker circuit-breaker/
    respawn path) via real ray.exceptions type checks, not string-matching
    on exception class names (the 2026-07-02 forensic audit found the prior
    string-matching filter let a real head-disconnect fall through to an
    unhandled crash with no reconnect attempt at all)."""


def _make_env(cfg: Dict[str, Any]):  # local import keeps Ray actor pickle-safe
    from env.analytical_env import AnalyticalDetectionEnv
    return AnalyticalDetectionEnv(cfg)


def _make_env_for_worker(cfg: Dict[str, Any], worker_idx: int, env_idx: int):
    return _make_env(cfg)


class _LocalWorker:
    """In-process fallback worker used when Ray is unavailable.  Has the
    same step_batch interface as the Ray actor below so the pool code
    can treat both uniformly."""

    def __init__(self, cfg: Dict[str, Any], envs_per_worker: int, base_seed: int, worker_idx: int):
        want = cfg.get("_code_fingerprint")
        if want is not None and want != code_fingerprint():
            raise RuntimeError(
                f"worker {worker_idx} on {socket.gethostname()} runs different env code than the driver "
                f"(fingerprint {code_fingerprint()} != {want}): this node missed cluster/sync_repo.sh")
        self.cfg = cfg
        self.k = int(envs_per_worker)
        self.worker_idx = int(worker_idx)
        self.base_seed = int(base_seed)
        self.envs = [_make_env_for_worker(cfg, worker_idx, i) for i in range(self.k)]
        self.obs: List[np.ndarray] = []
        self.ep_returns = [0.0] * self.k
        self.ep_steps = [0] * self.k
        self._reset_counter = 0
        # The fleet deconfliction layer inside the training loop (training.deconflict, env/deconflict.py): every observation row this
        # worker returns carries, after the policy's own observation, which drones are choosing a waypoint and which cells the layer
        # removes for them (the trainer splits them off). Computed HERE, next to the environment, where it is ~0.1 ms an env-step.
        self.layer = layer_enabled(cfg, self.envs[0])
        # training.decision_mask without the layer: each row carries just the n "deciding now" flags (ppo.train_sar trains on the steps where an action took effect).
        self.pick_cols = (not self.layer) and bool((cfg.get("training") or {}).get("decision_mask")) and bool(getattr(self.envs[0], "fleet_enabled", False)) and int(self.envs[0].n_drones) > 1
        self._geoms: List[Any] = [None] * self.k
        # training.desync_first_episode (2026-11-27): every env's FIRST episode ends at a random step, so the pool's missions are spread over the
        # hour instead of running in lockstep. With v7's ~12-minute sweeps, lockstep missions asked for cells in bursts at the same moments and most
        # 64-step rollouts held no decision at all (the policy gradient was zero in 9 updates of 12). Later episodes run in full.
        _desync = bool((cfg.get("training") or {}).get("desync_first_episode"))
        _rng = np.random.default_rng([self.base_seed, self.worker_idx, 0xD5])
        self.first_cap: List[Optional[int]] = [
            int(_rng.integers(1, max(int(getattr(env, "episode_steps", 2)), 2))) if _desync else None for env in self.envs]
        for i, env in enumerate(self.envs):
            self._apply_episode_severity(env)
            o, _ = env.reset(seed=self._seed_for(i))
            self.obs.append(self._row(i, env, o, fresh=True))

    def _row(self, i: int, env: Any, o: np.ndarray, fresh: bool = False) -> np.ndarray:
        """The observation row for env ``i``: ``o``, plus the layer's columns when the layer is on. ``fresh``: the env was just reset
        (its geometry may differ from the last episode's)."""
        if self.pick_cols:
            return np.concatenate([np.asarray(o, dtype=np.float32), picking_from_env(env).astype(np.float32)])
        if not self.layer:
            return o
        if fresh or self._geoms[i] is None:
            self._geoms[i] = FleetGeometry.from_env(env)
        n_actions = int(env.action_space.nvec[0])
        return np.concatenate([np.asarray(o, dtype=np.float32), layer_columns(env, self._geoms[i], o, n_actions)])

    def _seed_for(self, env_idx: int) -> int:
        self._reset_counter += 1
        return self.base_seed + self.worker_idx * 1_000_000 + env_idx * 1000 + self._reset_counter

    def _apply_episode_severity(self, env: Any) -> None:
        """Called once per episode, immediately before env.reset(): bridges
        the current curriculum state from ``self.cfg`` (updated by
        ``update_cfg()``) into the env so its reset() applies it.

        Two modes:
          * Network-aware curriculum (``lte_curriculum`` present): copy that
            distribution + transition-probability block into ``env.config``;
            the env's reset() samples this episode's severity and any
            mid-episode transition from it (works identically on the
            analytical and PX4/ns-3 backends via env.set_lte_severity()).
          * Legacy fixed severity (``_lte_severity_name`` present, no
            distribution): apply that single tier directly via
            env.set_lte_severity().
        """
        from ppo.config import deep_merge

        lte_curriculum = self.cfg.get("lte_curriculum")
        if lte_curriculum is not None:
            env.config = deep_merge(
                dict(getattr(env, "config", {})), {"lte_curriculum": lte_curriculum}
            )
            return

        severity_name = self.cfg.get("_lte_severity_name")
        if severity_name is not None:
            set_severity = getattr(env, "set_lte_severity", None)
            if set_severity is not None:
                try:
                    set_severity(severity_name)
                except Exception as exc:
                    print(f"[worker] WARN set_lte_severity failed: {exc}", flush=True)
                return
        lte_overrides = self.cfg.get("lte")
        if lte_overrides is not None:
            env.config = deep_merge(dict(getattr(env, "config", {})), {"lte": lte_overrides})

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
            cut = (not done) and self.first_cap[i] is not None and self.ep_steps[i] >= self.first_cap[i]
            if cut or done:
                self.first_cap[i] = None
            if cut:                                  # the desynchronising cut of a first episode: a time-limit truncation, not reported as a mission
                self.ep_returns[i] = 0.0
                self.ep_steps[i] = 0
                self._apply_episode_severity(env)
                o, _ = env.reset(seed=self._seed_for(i))
                row = self._row(i, env, o, fresh=True)
            elif done:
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
                self._apply_episode_severity(env)
                o, _ = env.reset(seed=self._seed_for(i))
                row = self._row(i, env, o, fresh=True)
            else:
                row = self._row(i, env, o)
            next_obs[i] = row
            self.obs[i] = row
        return {
            "obs": next_obs,
            "rewards": rewards,
            "dones": dones,
            "episodes": episode_payloads,
        }

    def get_initial_obs(self) -> np.ndarray:
        return np.stack(self.obs, axis=0).astype(np.float32)

    def update_cfg(self, overrides: Dict[str, Any]) -> None:
        """Record a curriculum-driven config change (see training/curriculum.py's
        ``CurriculumScheduler.pool_overrides()``), broadcast by
        ``EnvPool.apply_env_overrides()``.

        Deliberately does NOT touch any already-constructed env immediately:
        curriculum changes must apply "on the next reset(), not mid-episode"
        (avoids non-stationarity mid-flight). Instead this only updates
        ``self.cfg``, consulted by ``_apply_episode_severity()``, which
        every ``env.reset()`` call site in this class invokes immediately
        beforehand -- so the new severity takes effect starting each env's
        next episode, not this one.
        """
        from ppo.config import deep_merge

        self.cfg = deep_merge(self.cfg, overrides)
        domain_rand_cfg = overrides.get("_domain_randomization_config")
        if domain_rand_cfg is not None:
            for env in self.envs:
                if hasattr(env, "domain_randomizer"):
                    # Takes effect starting each env's next reset() (its
                    # DomainRandomizer.sample() call site), consistent with
                    # the "next reset, not mid-episode" contract above.
                    env.domain_randomizer.config = domain_rand_cfg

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
        "sensor_mode": str(info.get("sensor_mode", "thermal")),
        "effective_tp": float(info.get("effective_tp", 0.99)),
        "effective_fp": float(info.get("effective_fp", 0.02)),
        # the episode's link telemetry (report / command delivery, delay, packets per message: env/lte_link.py)
        "lte_severity": str(info.get("lte_severity", "")),
        **{k: (v if isinstance(v, str) else float(v)) for k, v in info.items() if k.startswith("link_")},
        **{k: float(v) for k, v in info.items() if k.startswith("fleet_")},       # crashes, near misses, swaps, video returns ... per training episode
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
        self.cfg = {**cfg, "_code_fingerprint": code_fingerprint()}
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

        # Fault-tolerance bookkeeping constants. The per-worker lists below
        # are sized once self.workers is finalised, not before -- for the
        # Ray path that's only known AFTER the retry-then-exclude init loop
        # (a worker that fails every attempt is excluded outright rather
        # than kept as a zero-obs placeholder, so the pool can end up
        # smaller than the requested n_workers from step 0).
        self._step_counter = 0
        self._RECENT_WINDOW_STEPS = 1000
        self._RECENT_FAIL_THRESHOLD = 5  # >5 failures in 1000 steps → isolate

        # Backend-aware RPC budgets. The analytical env inits in <1s and
        # steps in milliseconds, so tight timeouts there fail fast on a
        # genuinely wedged node. A HEALTHY px4_gazebo worker is a different
        # animal entirely: init = gz sim warmup (up to ~30s cold) + PX4 boot
        # + EKF2 origin/variance convergence (15-25s) + arm, and
        # _reset_drones() retries the whole connect sequence up to 3 times
        # at 120s each -- so a legitimate, eventually-successful init can
        # take several minutes. Steps are normally seconds, but the
        # episodes_per_full_restart boundary funnels that same full
        # restart+reconnect cycle through a step_batch() call. The previous
        # flat 30s/120s budgets (sized for the analytical backend) were
        # killing healthy PX4 workers mid-init -- observed live 2026-07-04:
        # driver logged GetTimeoutError at ~30s while the worker's own
        # connect_and_arm attempts were still legitimately in flight.
        self._INIT_TIMEOUT_S = 60.0         # building an env loads its ns-3 bank (memory-mapped) and indexes its place-bins
        self._STEP_TIMEOUT_S = 120.0

        # self._worker_ids[w] is the LOGICAL id of the worker currently at
        # position w in self.workers -- used for node_id/socket derivation
        # (_px4_worker_cfg) and seed derivation, kept separate from the
        # position itself because shrink_dead_workers() can later pop an
        # entry from the middle of self.workers, shifting positions but not
        # logical ids. self._next_worker_id is the next never-yet-used id
        # grow() should hand out; it only ever increases (see grow()'s
        # docstring for why reusing a dead worker's id would be a real
        # port/socket collision hazard, not just a cosmetic one).
        if self.use_ray:
            WorkerCls = _ray_worker_class()
            _INIT_RETRY_ATTEMPTS = 3
            self._worker_ids: List[int] = []
            obs_dim_hint: Optional[int] = None
            init_obs: List[np.ndarray] = []
            for logical_id in range(self.n_workers):
                actor = None
                obs = None
                for attempt in range(_INIT_RETRY_ATTEMPTS):
                    actor = WorkerCls.remote(cfg, envs_per_worker, base_seed, logical_id)
                    try:
                        obs = self._ray.get(actor.get_initial_obs.remote(), timeout=self._INIT_TIMEOUT_S)
                        break
                    except Exception as exc:
                        is_last = attempt == _INIT_RETRY_ATTEMPTS - 1
                        print(
                            f"[ray] worker {logical_id} init attempt {attempt + 1}/"
                            f"{_INIT_RETRY_ATTEMPTS} failed ({type(exc).__name__}) — "
                            + (
                                "giving up, excluding from pool (no zero-obs placeholder)."
                                if is_last else
                                "retrying with a fresh actor."
                            ),
                            flush=True,
                        )
                        try:
                            self._ray.kill(actor, no_restart=True)
                        except Exception:
                            pass
                        actor, obs = None, None
                if actor is None:
                    continue
                if obs_dim_hint is None:
                    obs_dim_hint = int(obs.shape[1])
                self.workers.append(actor)
                self._worker_ids.append(logical_id)
                init_obs.append(obs)

            if not self.workers:
                raise RuntimeError(
                    "[EnvPool] All Ray workers failed during init (after "
                    f"{_INIT_RETRY_ATTEMPTS} attempts each) — cannot start training."
                )
            # Ids of excluded workers must never be reused, so the next
            # fresh id is the ORIGINALLY requested count, not len(self.workers).
            self._next_worker_id = self.n_workers
            self.n_workers = len(self.workers)
            self.total_envs = self.n_workers * self.envs_per_worker
        else:
            self._worker_ids = list(range(self.n_workers))
            self._next_worker_id = self.n_workers
            for w in range(self.n_workers):
                self.workers.append(_LocalWorker(cfg, envs_per_worker, base_seed, w))
            init_obs = [w.get_initial_obs() for w in self.workers]

        self._worker_fail_count = [0] * self.n_workers          # cumulative failures
        self._worker_recent_fails = [0] * self.n_workers        # in trailing window
        self._worker_dead: List[bool] = [False] * self.n_workers

        # Flat obs buffer in canonical [W*K, D] order matching step output.
        self.last_obs = np.concatenate(init_obs, axis=0)
        self.obs_dim = int(self.last_obs.shape[1])

    # ------------------------------------------------------------------
    def grow(self, additional_workers: int) -> int:
        """Add ``additional_workers`` new worker actors to a live pool.

        Used for dynamic mid-run scale-up when train_sar.py's periodic
        cluster-size check (see train_sar.py's "cluster topology re-
        resolution" block) finds more CPUs/nodes available than the pool
        currently uses -- e.g. a node that was down at startup rejoined, or
        the cluster was resized. Existing workers/state are untouched; new
        workers get LOGICAL ids continuing from ``self._next_worker_id``
        (NOT ``self.n_workers`` -- those diverge once ``shrink_dead_workers()``
        has ever removed a worker, since removed ids are never reused) so
        their derived seeds/node_id/socket paths stay globally unique for
        the pool's lifetime. No-op (returns 0) for the local in-process
        fallback pool -- dynamic scaling only matters for the real Ray
        cluster case.

        Returns the number of workers actually added (may be less than
        requested if some new actors fail their fault-tolerant init).
        """
        if not self.use_ray or additional_workers <= 0:
            return 0

        WorkerCls = _ray_worker_class()
        start_id = self._next_worker_id
        self._next_worker_id += additional_workers
        new_workers = [
            WorkerCls.remote(self.cfg, self.envs_per_worker, self.base_seed, start_id + i)
            for i in range(additional_workers)
        ]

        new_init_obs: List[np.ndarray] = []
        added = 0
        for i, actor in enumerate(new_workers):
            worker_id = start_id + i
            try:
                obs = self._ray.get(actor.get_initial_obs.remote(), timeout=self._INIT_TIMEOUT_S)
                self.workers.append(actor)
                self._worker_ids.append(worker_id)
                self._worker_fail_count.append(0)
                self._worker_recent_fails.append(0)
                self._worker_dead.append(False)
                new_init_obs.append(obs)
                added += 1
            except Exception as exc:
                print(
                    f"[ray] grow(): new worker {worker_id} failed during init "
                    f"({type(exc).__name__}) — skipping it.",
                    flush=True,
                )
                try:
                    self._ray.kill(actor, no_restart=True)
                except Exception:
                    pass

        if added:
            self.n_workers += added
            self.total_envs = self.n_workers * self.envs_per_worker
            self.last_obs = np.concatenate([self.last_obs] + new_init_obs, axis=0)
            print(f"[ray] grow(): added {added}/{additional_workers} workers "
                  f"(pool now {self.n_workers} workers, {self.total_envs} envs).", flush=True)
        return added

    # ------------------------------------------------------------------
    def _respawn_worker(self, w: int) -> None:
        """Kill a dead Ray actor and replace it with a fresh one at slot *w*."""
        # Best-effort graceful close before the hard kill: for the PX4/Gazebo
        # backend this lets the (possibly still-partially-alive) actor tear
        # down its PX4 SITL + Gazebo Harmonic + ns-3 daemon process group
        # (see PX4GazeboDetectionEnv.close()) so the replacement worker's
        # process group at the same (node_id, slot) address doesn't fail to
        # bind an already-held MAVLink port / ns-3 Unix socket. A genuinely
        # crashed/unreachable actor will simply time out here; its orphaned
        # children are left for cluster/cleanup.sh to reap.
        try:
            # px4_gazebo teardown (killpg TERM -> wait -> KILL across three
            # child process groups) legitimately needs more than the old 5s
            # budget; cutting it short orphans port-holding children the
            # replacement worker then trips over.
            close_timeout = 5.0
            self._ray.get(self.workers[w].close.remote(), timeout=close_timeout)
        except Exception:
            pass
        try:
            self._ray.kill(self.workers[w], no_restart=True)
        except Exception:
            pass
        WorkerCls = _ray_worker_class()
        # Reuse this SLOT's existing logical id (self._worker_ids[w]), not
        # the positional index w itself -- they diverge once
        # shrink_dead_workers() has ever popped an entry from earlier in
        # the list. Passing w here would silently reintroduce the same
        # node_id/socket-path collision class as the mavsdk_server port
        # leak fixed elsewhere this session, just via id reuse instead of
        # a leaked OS process.
        worker_id = self._worker_ids[w]
        self.workers[w] = WorkerCls.remote(
            self.cfg, self.envs_per_worker, self.base_seed, worker_id
        )
        print(f"[ray] respawned worker {worker_id} (slot {w})", flush=True)

    def shrink_dead_workers(self) -> int:
        """Permanently remove every currently-dead worker from the pool --
        the counterpart to grow(), and the fix for the "continuing with
        zero obs" behavior: a dead worker used to keep its slot in
        self.workers/self.last_obs forever, silently feeding the trainer an
        inert zero-obs/done=1 row every step for the rest of the run.
        Popping it instead means total_envs shrinks and the trainer simply
        stops paying for a slot that can't come back on its own -- see
        ppo/train_sar.py's per-iteration call site (NOT gated to the
        50-iteration scale-up cadence like grow(): removing an
        already-dead entry from these lists is a free local operation, no
        Ray-actor spin-up cost to debounce, so there's no reason to delay
        it and prolong the fake-row window).

        Must only be called between rollouts, never mid-rollout-collection
        -- shrinking self.total_envs while a rollout's per-step buffers
        (obs_buf/rew_buf/... in train_sar.py) are still being appended
        would make their np.stack() shapes inconsistent across steps.

        Removed workers' logical ids are never reused (self._next_worker_id
        is untouched here) -- see grow()'s docstring for why reuse would be
        a port/socket collision hazard.

        No-op (returns 0) for the local in-process fallback pool, mirroring
        grow()'s contract -- _LocalWorker has no failure/circuit-breaker
        path to mark itself dead in the first place.

        Returns the number of workers removed. Raises RuntimeError if this
        would remove every remaining worker (nothing left to train on).
        """
        if not self.use_ray:
            return 0
        dead_positions = [w for w, dead in enumerate(self._worker_dead) if dead]
        if not dead_positions:
            return 0
        if len(dead_positions) >= self.n_workers:
            raise RuntimeError(
                "[EnvPool] shrink_dead_workers(): every remaining worker is "
                "dead -- cannot continue training with zero live envs."
            )

        for w in dead_positions:
            try:
                self._ray.kill(self.workers[w], no_restart=True)
            except Exception:
                pass

        keep = [w for w in range(self.n_workers) if not self._worker_dead[w]]
        # Slice self.last_obs using the OLD n_workers/envs_per_worker layout
        # -- must happen before self.n_workers is reassigned below.
        obs_rows = [
            self.last_obs[w * self.envs_per_worker:(w + 1) * self.envs_per_worker]
            for w in keep
        ]
        removed_ids = [self._worker_ids[w] for w in dead_positions]

        self.workers = [self.workers[w] for w in keep]
        self._worker_ids = [self._worker_ids[w] for w in keep]
        self._worker_fail_count = [self._worker_fail_count[w] for w in keep]
        self._worker_recent_fails = [self._worker_recent_fails[w] for w in keep]
        self._worker_dead = [False] * len(keep)

        removed = self.n_workers - len(keep)
        self.n_workers = len(keep)
        self.total_envs = self.n_workers * self.envs_per_worker
        self.last_obs = np.concatenate(obs_rows, axis=0)

        print(
            f"[ray] shrink_dead_workers(): removed {removed} dead worker(s) "
            f"(logical ids {removed_ids}) -- pool now {self.n_workers} "
            f"workers, {self.total_envs} envs.",
            flush=True,
        )
        return removed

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
                res = self._ray.get(future, timeout=self._STEP_TIMEOUT_S)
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
                        self.workers[w].get_initial_obs.remote(), timeout=self._INIT_TIMEOUT_S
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
                # Backend-sized budget per step (see _STEP_TIMEOUT_S in
                # __init__): fails fast for analytical envs, but tolerates a
                # px4_gazebo worker's legitimate full-restart episode
                # boundary instead of declaring it hung.
                live_results = self._ray.get(live_futures, timeout=self._STEP_TIMEOUT_S)
                # Stitch results back in original worker order.
                it = iter(live_results)
                results = [
                    self._dead_worker_result() if self._worker_dead[w] else next(it)
                    for w in range(self.n_workers)
                ]
            except self._ray.exceptions.GetTimeoutError:
                print(
                    f"[ray] WARNING: step timeout ({self._STEP_TIMEOUT_S:.0f} s) — identifying hung"
                    " workers and respawning them.",
                    flush=True,
                )
                results = self._recover_results(per_worker, futures)
            except (
                self._ray.exceptions.RayActorError,   # covers ActorDiedError, ActorUnavailableError
                self._ray.exceptions.WorkerCrashedError,
                self._ray.exceptions.NodeDiedError,    # a WORKER's node dying -- respawn reschedules
            ) as exc:                                  # the actor onto a surviving node automatically
                print(
                    f"[ray] WARNING: actor died during step ({type(exc).__name__}) — respawning.",
                    flush=True,
                )
                results = self._recover_results(per_worker, futures)
            except self._ray.exceptions.RayTaskError as exc:
                # The RPC executed and the WORKER'S OWN CODE raised — e.g. a
                # px4_gazebo env's wait_for_sim_time_advance() TimeoutError
                # when its gz sim died mid-episode. This must be handled as
                # a single-worker failure BEFORE the head-disconnect clause
                # below: ray surfaces remote exceptions as dynamic
                # RayTaskError(<original type>) subclasses, and builtin
                # TimeoutError subclasses OSError, so without this clause a
                # single worker's sim stall pattern-matched (ConnectionError,
                # OSError) and escalated to a FULL EnvPool rebuild (~15 min
                # at px4 scale) instead of one worker respawn. Observed live
                # 2026-07-04 on the first post-EGL-fix stage-3 run.
                print(
                    f"[ray] WARNING: worker code raised during step "
                    f"({type(exc.cause).__name__ if getattr(exc, 'cause', None) is not None else 'RayTaskError'}) "
                    f"— respawning the failed worker only.",
                    flush=True,
                )
                results = self._recover_results(per_worker, futures)
            except (
                self._ray.exceptions.LocalRayletDiedError,  # the DRIVER's own raylet/session is gone
                self._ray.exceptions.RaySystemError,
                ConnectionError,
                OSError,
            ) as exc:
                raise RayHeadDisconnected(
                    f"driver lost connection to the Ray cluster ({type(exc).__name__}: {exc}) -- "
                    "every actor handle in this pool is now stale; the caller must rebuild the "
                    "EnvPool against a fresh ray.init() session, not respawn individual workers."
                ) from exc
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

    def apply_env_overrides(self, overrides: Dict[str, Any]) -> None:
        """Broadcast a curriculum-driven config change to every worker (see
        training/curriculum.py).  Applied on each worker's next reset()/step()
        boundary, not mid-episode -- see ``_LocalWorker.update_cfg``."""
        from ppo.config import deep_merge

        self.cfg = deep_merge(self.cfg, overrides)
        if self.use_ray:
            self._ray.get([w.update_cfg.remote(overrides) for w in self.workers])
        else:
            for w in self.workers:
                w.update_cfg(overrides)

    def close(self) -> None:
        if self.use_ray:
            try:
                # Best-effort graceful close first: lets a still-reachable
                # actor tear down its own PX4/Gazebo/ns-3 process group
                # (see PX4GazeboDetectionEnv.close()) before the actor
                # process itself is killed. A crashed/unreachable actor
                # will time out here and its orphaned child processes are
                # left for cluster/cleanup.sh to reap on the next
                # preflight -- ray.kill() only terminates the actor's own
                # process, not grandchildren started with os.setsid().
                self._ray.get(
                    [w.close.remote() for w in self.workers],
                    timeout=10.0,
                )
            except Exception:
                pass
            try:
                for w in self.workers:
                    self._ray.kill(w, no_restart=True)
            except Exception:
                pass
        else:
            for w in self.workers:
                w.close()
