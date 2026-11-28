"""Fault-tolerance tests for ppo.ray_env_pool.EnvPool.

Uses a real, but tiny, LOCAL (single-machine, not connected to any real
cluster) Ray session -- these tests actually exercise the circuit-breaker/
respawn path against genuine Ray actor failures, not mocks, closing the
"unverified fault tolerance" gap flagged by the 2026-07-02 forensic audit
(the respawn/circuit-breaker logic previously had comments describing its
intended behavior but no test exercising it).
"""

from __future__ import annotations

import numpy as np
import pytest

ray = pytest.importorskip("ray")

from ppo.ray_env_pool import EnvPool, RayHeadDisconnected
from ppo.config import BASE_EXPERIMENT


@pytest.fixture(scope="module", autouse=True)
def local_ray_session():
    # address="local" forces a brand-new, isolated local Ray instance even
    # when this machine is already running (or connected to) the real
    # cluster's head node -- without it, plain ray.init() auto-discovers
    # and joins whatever cluster is already running locally, which is not
    # what these tests want (they need their own throwaway session so
    # ray.kill()/actor-failure simulation can't disturb real training runs).
    ray.init(address="local", num_cpus=4, include_dashboard=False,
              ignore_reinit_error=True, logging_level="ERROR")
    yield
    ray.shutdown()


def make_pool(n_workers: int = 2, envs_per_worker: int = 1) -> EnvPool:
    cfg = dict(BASE_EXPERIMENT)  # n_drones=1, the real single-drone setup
    return EnvPool(cfg=cfg, n_workers=n_workers, envs_per_worker=envs_per_worker, base_seed=0, use_ray=True)


def make_actions(pool: EnvPool) -> np.ndarray:
    # [n_drones waypoint idx | n_drones alt idx], n_drones=1.
    n_drones = 1
    return np.zeros((pool.total_envs, 2 * n_drones), dtype=np.int64)


def test_pool_constructs_and_steps():
    pool = make_pool()
    try:
        obs, rewards, dones, episodes = pool.step(make_actions(pool))
        assert obs.shape[0] == pool.total_envs
        assert rewards.shape[0] == pool.total_envs
        assert dones.shape[0] == pool.total_envs
        assert pool.alive_worker_count() == pool.n_workers
    finally:
        pool.close()


def test_respawn_after_actor_killed():
    """Killing a worker actor mid-run must not crash step() -- the
    respawn path should replace it and training continues."""
    pool = make_pool(n_workers=2)
    try:
        ray.kill(pool.workers[0], no_restart=True)
        # First step after the kill: the RPC to the dead actor fails: this
        # should trigger _recover_results -> _respawn_worker, not raise.
        obs, rewards, dones, episodes = pool.step(make_actions(pool))
        assert obs.shape[0] == pool.total_envs
        # The pool should still report both workers as "alive" post-respawn
        # (respawn replaces the actor rather than isolating it, unless the
        # circuit-breaker's failure threshold was exceeded).
        assert pool.alive_worker_count() == pool.n_workers
    finally:
        pool.close()


def test_circuit_breaker_isolates_chronically_failing_worker():
    """A worker exceeding the failure threshold within the trailing window
    must be marked dead and excluded from further RPCs, rather than
    retried forever."""
    pool = make_pool(n_workers=2)
    try:
        threshold = pool._RECENT_FAIL_THRESHOLD
        # Simulate repeated failures directly against _recover_results,
        # which is what step() delegates to on any per-worker RPC failure.
        per_worker = make_actions(pool).reshape(pool.n_workers, pool.envs_per_worker, -1)
        # A future that raises when .get()'d, forcing _recover_results down
        # its failure-handling branch on every call.
        class _AlwaysFailsFuture:
            pass

        bad_future = _AlwaysFailsFuture()
        futures = [bad_future, pool.workers[1].step_batch.remote(per_worker[1])]

        for _ in range(threshold + 2):
            futures[0] = _AlwaysFailsFuture()
            pool._recover_results(per_worker, futures)

        assert pool._worker_dead[0] is True
        assert pool.alive_worker_count() == pool.n_workers - 1
        # A dead worker must not trigger any further RPC -- _recover_results
        # should short-circuit to the inert placeholder for it.
        results = pool._recover_results(per_worker, futures)
        assert results[0]["dones"].all()
    finally:
        pool.close()


def test_grow_adds_workers_and_extends_obs():
    pool = make_pool(n_workers=1)
    try:
        before_workers = pool.n_workers
        before_envs = pool.total_envs
        before_obs_rows = pool.last_obs.shape[0]

        added = pool.grow(2)

        assert added == 2
        assert pool.n_workers == before_workers + 2
        assert pool.total_envs == before_envs + 2 * pool.envs_per_worker
        assert pool.last_obs.shape[0] == before_obs_rows + 2 * pool.envs_per_worker
        assert pool.alive_worker_count() == pool.n_workers

        # The grown pool must actually be steppable end-to-end.
        obs, rewards, dones, episodes = pool.step(make_actions(pool))
        assert obs.shape[0] == pool.total_envs
    finally:
        pool.close()


def test_grow_is_noop_for_local_fallback_pool():
    cfg = dict(BASE_EXPERIMENT)
    pool = EnvPool(cfg=cfg, n_workers=1, envs_per_worker=1, base_seed=0, use_ray=False)
    try:
        before = pool.n_workers
        added = pool.grow(3)
        assert added == 0
        assert pool.n_workers == before
    finally:
        pool.close()


def test_init_excludes_worker_that_fails_every_retry_attempt(monkeypatch):
    """A worker that fails get_initial_obs() on every one of its 3 retry
    attempts must be excluded entirely from the pool -- NOT kept with a
    fake zero-obs placeholder row (the exact "continuing with zero obs"
    behavior this was fixed to eliminate). The pool should simply start
    smaller, with no gap in the remaining workers' data."""
    cfg = dict(BASE_EXPERIMENT)
    real_get = ray.get
    # EnvPool.__init__ calls self._ray.get(...) once per (worker, attempt),
    # in order: worker 0 attempt 1/2/3 (all fail here), then worker 1
    # attempt 1 (succeeds) -- exactly 3 failures before the first success.
    calls = {"n": 0}

    def _flaky_get(ref, *args, **kwargs):
        if calls["n"] < 3:
            calls["n"] += 1
            raise ray.exceptions.GetTimeoutError("simulated init timeout")
        return real_get(ref, *args, **kwargs)

    monkeypatch.setattr(ray, "get", _flaky_get)
    try:
        pool = EnvPool(cfg=cfg, n_workers=2, envs_per_worker=1, base_seed=0, use_ray=True)
    finally:
        monkeypatch.undo()
    try:
        assert calls["n"] == 3  # confirms all 3 retry attempts actually ran
        assert pool.n_workers == 1
        assert pool.total_envs == pool.envs_per_worker
        assert pool.last_obs.shape[0] == pool.envs_per_worker
        # Worker 0 (logical id 0) is the one that was excluded; the
        # survivor keeps its own logical id (1), not renumbered to 0.
        assert pool._worker_ids == [1]
        assert pool.alive_worker_count() == 1

        obs, rewards, dones, episodes = pool.step(make_actions(pool))
        assert obs.shape[0] == pool.total_envs
    finally:
        pool.close()


def test_init_raises_when_every_worker_fails_every_attempt(monkeypatch):
    cfg = dict(BASE_EXPERIMENT)
    calls = {"n": 0}

    def _always_fails(ref, *args, **kwargs):
        calls["n"] += 1
        raise ray.exceptions.GetTimeoutError("simulated init timeout")

    monkeypatch.setattr(ray, "get", _always_fails)
    try:
        with pytest.raises(RuntimeError, match="All Ray workers failed during init"):
            EnvPool(cfg=cfg, n_workers=1, envs_per_worker=1, base_seed=0, use_ray=True)
        assert calls["n"] == 3  # all 3 retry attempts for the single worker
    finally:
        monkeypatch.undo()


def test_shrink_dead_workers_removes_isolated_worker():
    """Counterpart to test_circuit_breaker_isolates_chronically_failing_worker:
    once the circuit breaker marks a worker dead, shrink_dead_workers() must
    actually remove its slot (not just isolate it in place forever)."""
    pool = make_pool(n_workers=2)
    try:
        threshold = pool._RECENT_FAIL_THRESHOLD
        per_worker = make_actions(pool).reshape(pool.n_workers, pool.envs_per_worker, -1)

        class _AlwaysFailsFuture:
            pass

        futures = [_AlwaysFailsFuture(), pool.workers[1].step_batch.remote(per_worker[1])]
        for _ in range(threshold + 2):
            futures[0] = _AlwaysFailsFuture()
            pool._recover_results(per_worker, futures)
        assert pool._worker_dead[0] is True

        dead_worker_id = pool._worker_ids[0]
        before_obs_rows = pool.last_obs.shape[0]

        removed = pool.shrink_dead_workers()

        assert removed == 1
        assert pool.n_workers == 1
        assert pool.total_envs == pool.envs_per_worker
        assert pool.last_obs.shape[0] == before_obs_rows - pool.envs_per_worker
        assert dead_worker_id not in pool._worker_ids
        assert pool._worker_dead == [False]
        assert pool.alive_worker_count() == pool.n_workers

        # Pool must still be steppable with the smaller worker count.
        obs, rewards, dones, episodes = pool.step(make_actions(pool))
        assert obs.shape[0] == pool.total_envs
    finally:
        pool.close()


def test_shrink_dead_workers_is_noop_when_none_dead():
    pool = make_pool(n_workers=2)
    try:
        before_n = pool.n_workers
        removed = pool.shrink_dead_workers()
        assert removed == 0
        assert pool.n_workers == before_n
    finally:
        pool.close()


def test_shrink_dead_workers_is_noop_for_local_fallback_pool():
    cfg = dict(BASE_EXPERIMENT)
    pool = EnvPool(cfg=cfg, n_workers=1, envs_per_worker=1, base_seed=0, use_ray=False)
    try:
        removed = pool.shrink_dead_workers()
        assert removed == 0
    finally:
        pool.close()


def test_shrink_dead_workers_raises_when_all_workers_dead():
    pool = make_pool(n_workers=1)
    try:
        threshold = pool._RECENT_FAIL_THRESHOLD
        per_worker = make_actions(pool).reshape(pool.n_workers, pool.envs_per_worker, -1)

        class _AlwaysFailsFuture:
            pass

        futures = [_AlwaysFailsFuture()]
        for _ in range(threshold + 2):
            futures[0] = _AlwaysFailsFuture()
            pool._recover_results(per_worker, futures)
        assert pool._worker_dead[0] is True

        with pytest.raises(RuntimeError, match="every remaining worker is dead"):
            pool.shrink_dead_workers()
    finally:
        pool.close()


def test_shrink_then_grow_does_not_reuse_worker_id():
    """A logical worker id freed by shrink_dead_workers() must never be
    handed to a later grow() -- reusing it would collide on the same
    node_id-derived ports/sockets as a still-live worker that happens to
    share the (coincidentally reused) id, the same failure class as the
    mavsdk_server port leak fixed elsewhere in this codebase."""
    pool = make_pool(n_workers=2)
    try:
        threshold = pool._RECENT_FAIL_THRESHOLD
        per_worker = make_actions(pool).reshape(pool.n_workers, pool.envs_per_worker, -1)

        class _AlwaysFailsFuture:
            pass

        futures = [_AlwaysFailsFuture(), pool.workers[1].step_batch.remote(per_worker[1])]
        for _ in range(threshold + 2):
            futures[0] = _AlwaysFailsFuture()
            pool._recover_results(per_worker, futures)

        removed_id = pool._worker_ids[0]
        pool.shrink_dead_workers()
        assert removed_id not in pool._worker_ids

        added = pool.grow(1)
        assert added == 1
        assert removed_id not in pool._worker_ids
    finally:
        pool.close()


def test_head_disconnect_raises_distinct_exception_not_worker_respawn(monkeypatch):
    """A driver-side connection-loss error (e.g. the local raylet dying)
    must surface as RayHeadDisconnected, not be silently treated as an
    ordinary single-worker failure (the exact gap the 2026-07-02 forensic
    audit found in the old string-matching exception filter)."""
    pool = make_pool(n_workers=1)
    try:
        def _raise_system_error(*args, **kwargs):
            raise ray.exceptions.RaySystemError("simulated head/session failure")

        monkeypatch.setattr(pool._ray, "get", _raise_system_error)
        with pytest.raises(RayHeadDisconnected):
            pool.step(make_actions(pool))
    finally:
        monkeypatch.undo()
        pool.close()


def test_layered_pool_rows_carry_the_deconfliction_columns_and_survive_a_respawn():
    """v4: with training.deconflict the pool's rows are observation + [choosing flags, blocked cells]; the width is the same after a worker is killed and
    respawned, and the columns split back into what the trainer reads (env.deconflict.split_layer_columns)."""
    from env.deconflict import layer_width, split_layer_columns
    from ppo.config import deep_merge
    from tests.kit_fleet_fixture import field_fleet_experiment

    cfg = deep_merge({k: v for k, v in field_fleet_experiment().items() if k != "episode_randomization"}, {"training": {"deconflict": True}})
    pool = EnvPool(cfg=cfg, n_workers=2, envs_per_worker=1, base_seed=0, use_ray=True)
    try:
        n, a_dim = 3, 101
        obs_dim = pool.obs_dim - layer_width(n, a_dim)
        assert obs_dim > 0 and pool.last_obs.shape == (pool.total_envs, pool.obs_dim)
        acts = np.zeros((pool.total_envs, 2 * n), dtype=np.int64)
        rows, *_ = pool.step(acts)
        core, pick, base = split_layer_columns(rows, obs_dim, n, a_dim)
        assert core.shape == (pool.total_envs, obs_dim) and pick.shape == (pool.total_envs, n) and base.shape == (pool.total_envs, n, a_dim)
        assert not base[~np.repeat(pick[:, :, None], a_dim, axis=2)].any()           # only a drone that is choosing has cells removed
        ray.kill(pool.workers[0])
        rows2, *_ = pool.step(acts)
        assert rows2.shape == rows.shape
    finally:
        pool.close()
