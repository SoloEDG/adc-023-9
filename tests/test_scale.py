"""Contract tests for per-task value-scale adaptation (feature iteration 9)."""
import math
import unittest

from arl.fragments import Fragment
from arl.tasks import build_seed29_dataset
from arl.scale import (
    ScaleRegistry, ScaleTrainer, collect_known_states,
)
from arl.scale_reference import (
    ReferenceDriver, reference_batch_gradient,
    reference_finite_difference_gradient, run_naive_sequence,
)

UNITS = {0: 1.0, 1: 100.0, 2: 0.01}


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class StatsMomentTests(unittest.TestCase):
    def test_no_history_defaults_and_cumulative_population(self):
        reg = ScaleRegistry(units=UNITS)
        plan = reg.snapshot()
        self.assertEqual(plan.version, 0)
        for stat in plan.stats:
            self.assertEqual((stat.count, stat.mean, stat.std), (0, 0.0, 1.0))

        reg.commit('b1', {0: [1.0, 2.0, 3.0]})
        s0 = reg.current_stat(0)
        self.assertEqual(s0.count, 3)
        self.assertAlmostEqual(s0.mean, 2.0, places=15)
        self.assertAlmostEqual(s0.std, math.sqrt(2.0 / 3.0), places=14)
        # Tasks never committed keep the no-history contract.
        self.assertEqual(reg.current_stat(2).std, 1.0)
        self.assertEqual(reg.version, 1)

    def test_std_floor_and_equal_weight_once(self):
        reg = ScaleRegistry()
        reg.commit('b1', {5: [7.0, 7.0, 7.0]})
        s = reg.current_stat(5)
        self.assertEqual((s.count, s.mean, s.std), (3, 7.0, 1e-4))
        # Each valid transition counts exactly once: a second disjoint batch
        # accumulates count/sums rather than replacing or double weighting.
        reg.commit('b2', {5: [9.0]})
        s2 = reg.current_stat(5)
        self.assertEqual(s2.count, 4)
        self.assertAlmostEqual(s2.mean, (7.0 * 3 + 9.0) / 4, places=15)
        self.assertGreaterEqual(s2.std, 1e-4)

    def test_duplicate_commit_does_not_advance(self):
        reg = ScaleRegistry(units=UNITS)
        first = reg.commit('dup', {0: [1.0, 2.0]})
        again = reg.commit('dup', {0: [999.0]})
        self.assertIs(first, again)
        self.assertEqual(reg.version, 1)
        self.assertEqual(reg.current_stat(0).count, 2)
        self.assertEqual(reg.current_stat(0).mean, 1.5)

    def test_make_stat_rejects_nan(self):
        with self.assertRaises(ValueError):
            ScaleRegistry().commit('bad', {0: [1.0, float('nan')]})


class ScenarioRecordTests(unittest.TestCase):
    def test_seed29_shape_and_true_units(self):
        ds = build_seed29_dataset(seed=29, episodes=256, units=(1.0, 100.0, 0.01))
        self.assertEqual((ds.seed, len(ds.tasks)), (29, 3))
        self.assertEqual(ds.units, (1.0, 100.0, 0.01))
        self.assertEqual(ds.total_episodes, 768)
        self.assertEqual(len(ds.batches), 16)
        self.assertTrue(all(len(b) == 48 for b in ds.batches))
        self.assertEqual(ds.total_transitions, sum(len(f.rows) for b in ds.batches for f in b))
        for task, unit in zip(ds.tasks, ds.units):
            for f in ds.episodes_by_task[task]:
                self.assertEqual(f.task, task)
                self.assertTrue(all(r.task == task and r.unit == unit for r in f.rows))
                for r in f.rows:
                    scaled_base = r.reward / unit
                    self.assertTrue(
                        abs(abs(scaled_base) - 1.0) < 1e-12
                        or abs(abs(scaled_base) - 0.25) < 1e-12)
        # Deterministic rebuild with the same seed and default behavior policy.
        ds2 = build_seed29_dataset(seed=29, episodes=256, units=(1.0, 100.0, 0.01))
        self.assertEqual([f.identity for f in ds.all_fragments()],
                         [f.identity for f in ds2.all_fragments()])
        self.assertEqual([r.reward for f in ds.all_fragments() for r in f.rows],
                         [r.reward for f in ds2.all_fragments() for r in f.rows])

    def test_unit_magnitudes_separated(self):
        ds = build_seed29_dataset(episodes=8, per_batch=4)
        max_abs = {}
        for t in ds.tasks:
            max_abs[t] = max(abs(r.reward) for f in ds.episodes_by_task[t] for r in f.rows)
        self.assertGreater(max_abs[1], 50.0)    # unit 100 -> +/-100 / -25
        self.assertLess(max_abs[2], 0.05)      # unit 0.01 -> 0.01 / 0.0025
        self.assertGreater(max_abs[0], 0.5)


class SubmissionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ds = build_seed29_dataset(episodes=12, per_batch=4)
        self.units = dict(zip(self.ds.tasks, self.ds.units))

    def test_pending_fragments_and_pinned_plan(self):
        trainer = ScaleTrainer(units=self.units)
        # Merely holding/evaluating fragments does not advance statistics.
        _ = trainer.evaluate_batch(self.ds.batches[0])
        self.assertEqual(trainer.registry.version, 0)
        self.assertEqual(trainer.state.step, 0)
        sub = trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        self.assertEqual(sub.plan_version, 0)
        self.assertEqual(sub.commit.version, 1)
        self.assertEqual(trainer.registry.version, 1)
        # Every contribution in the batch used the same scale version.
        self.assertTrue(all(r.plan_version == 0 for r in sub.evaluation.results))
        for r in sub.evaluation.results:
            stat = trainer.registry.snapshot().stat_for(r.task)
            self.assertEqual((r.mean, r.std), (0.0, 1.0))  # first plan is identity

    def test_failed_batch_is_atomic(self):
        trainer = ScaleTrainer(units=self.units)
        trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        fp_model = trainer.model_fingerprint()
        fp_full = trainer.fingerprint()
        version = trainer.registry.version
        counts = {t: trainer.registry.current_stat(t).count for t in self.ds.tasks}
        bad = Fragment(99, 0, 0, 999, 0.0, self.ds.batches[0][0].rows, task=0)
        with self.assertRaises(ValueError):
            trainer.submit('bad-future', [bad])
        with self.assertRaises(ValueError):
            trainer.submit('bad-empty', [])
        self.assertEqual(trainer.model_fingerprint(), fp_model)
        self.assertEqual(trainer.fingerprint(), fp_full)
        self.assertEqual(trainer.registry.version, version)
        self.assertEqual(trainer.state.step, 1)
        for t in self.ds.tasks:
            self.assertEqual(trainer.registry.current_stat(t).count, counts[t])

    def test_duplicate_submission_no_double_advance(self):
        trainer = ScaleTrainer(units=self.units)
        trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        fp = trainer.fingerprint()
        version = trainer.registry.version
        counts = {t: trainer.registry.current_stat(t).count for t in self.ds.tasks}
        dup = trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        self.assertTrue(dup.duplicate)
        self.assertEqual(trainer.fingerprint(), fp)
        self.assertEqual(trainer.registry.version, version)
        self.assertEqual(trainer.state.step, 1)
        for t in self.ds.tasks:
            self.assertEqual(trainer.registry.current_stat(t).count, counts[t])
        # Registry-level idempotency holds independently of the trainer cache.
        reg2 = ScaleRegistry(units=self.units)
        r1 = reg2.commit('same-id', {0: [1.0]})
        r2 = reg2.commit('same-id', {0: [1e9]})
        self.assertIs(r1, r2)
        self.assertEqual(reg2.version, 1)
        self.assertEqual(reg2.current_stat(0).count, 1)

    def test_value_preservation_after_scale_only_change(self):
        trainer = ScaleTrainer(units=self.units)
        for k in range(2):
            trainer.submit(self.ds.batch_ids[k], self.ds.batches[k])
        known = collect_known_states(trainer.state.policy, self.ds.all_fragments())
        before = trainer.predict_true(known)
        fp_model = trainer.model_fingerprint()
        plan = trainer.registry.snapshot()
        ev = trainer.evaluate_batch(self.ds.batches[2], plan)
        receipt = trainer.registry.commit('scale-only-probe', ev.targets_by_task())
        after = trainer.predict_true(known)
        self.assertEqual(max_abs(before, after), 0.0)
        self.assertLessEqual(max_abs(before, after), 1e-10)
        self.assertEqual(trainer.model_fingerprint(), fp_model)
        self.assertEqual(receipt.version, 3)

    def test_true_units_restoration(self):
        trainer = ScaleTrainer(units=self.units)
        sub = trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        for r in sub.evaluation.results:
            # Denormalising the std-coordinate target recovers the true target.
            restored = tuple(r.std * yn + r.mean for yn in r.targets_norm)
            self.assertLess(max_abs(restored, r.targets_true), 1e-12)
            # Reported values are true-unit affine maps of shared head output.
            restored_v = tuple(r.std * q + r.mean for q in r.q_values)
            self.assertLess(max_abs(restored_v, r.values_true), 1e-12)
            # Advantages are finite and in the true reward scale (task 1 large).
            self.assertTrue(all(math.isfinite(a) for a in r.advantages_true))
        task1 = next(r for r in sub.evaluation.results if r.task == 1)
        self.assertGreater(max(abs(a) for a in task1.advantages_true), 1.0)
        task2 = next(r for r in sub.evaluation.results if r.task == 2)
        self.assertLess(max(abs(a) for a in task2.advantages_true), 5.0)


class GradientReferenceTests(unittest.TestCase):
    def setUp(self):
        self.ds = build_seed29_dataset(episodes=12, per_batch=4)
        self.units = dict(zip(self.ds.tasks, self.ds.units))

    def test_gradient_matches_independent_reference_and_fd(self):
        trainer = ScaleTrainer(units=self.units)
        for k in range(2):
            trainer.submit(self.ds.batch_ids[k], self.ds.batches[k])
        plan = trainer.registry.snapshot()
        batch = self.ds.batches[2]
        theta = trainer.state.policy.theta
        ours = trainer.evaluate_batch(batch, plan)
        ref = reference_batch_gradient(theta, batch, plan)
        self.assertLessEqual(max_abs(ours.gradient, ref['gradient']), 1e-8)
        fd, _ = reference_finite_difference_gradient(theta, batch, plan, eps=1e-5)
        self.assertLess(max_abs(fd, ref['gradient']), 1e-6)

    def test_end_to_end_matches_reference_driver(self):
        trainer = ScaleTrainer(units=self.units)
        driver = ReferenceDriver(units=self.units)
        g_err = th_err = 0.0
        for bid, batch in zip(self.ds.batch_ids, self.ds.batches):
            sub = trainer.submit(bid, batch)
            rec = driver.run_batch(bid, batch)
            g_err = max(g_err, max_abs(sub.evaluation.gradient, rec['gradient']))
            th_err = max(th_err, max_abs(trainer.state.policy.theta, rec['theta']))
        self.assertLessEqual(g_err, 1e-8)
        self.assertLessEqual(th_err, 1e-8)
        # Streaming and naive full-history statistics agree.
        naive = run_naive_sequence(self.ds.batches, self.ds.batch_ids, self.units)
        for t in self.ds.tasks:
            s_stream = trainer.registry.current_stat(t)
            s_naive = naive['stats'].snapshot_plan().stat_for(t)
            self.assertEqual(s_stream.count, s_naive.count)
            self.assertAlmostEqual(s_stream.mean, s_naive.mean, places=12)
            self.assertAlmostEqual(s_stream.std, s_naive.std, places=12)

    def test_shared_model_is_single_seven_param_policy(self):
        trainer = ScaleTrainer(units=self.units)
        sub = trainer.submit(self.ds.batch_ids[0], self.ds.batches[0])
        self.assertEqual(len(trainer.state.policy.theta), 7)
        self.assertEqual(len(sub.evaluation.gradient), 7)
        tasks = {r.task for r in sub.evaluation.results}
        self.assertEqual(tasks, {0, 1, 2})
        self.assertEqual(len(trainer.state.anchors), 3)
        # Task state contains scale coefficients only -- no parameter vectors.
        for anchor in trainer.state.anchors.values():
            self.assertEqual(type(anchor).__name__, 'TaskAnchor')
            self.assertTrue(all(math.isfinite(x) for x in
                                (anchor.mean, anchor.std, anchor.unit)))


if __name__ == '__main__':
    unittest.main()
