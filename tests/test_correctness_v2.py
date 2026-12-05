"""Regression tests for defects discovered in the synthetic v1 model."""
import unittest
from unittest.mock import patch

import agent_hangzhou.engine.simulation as simulation_module
from agent_hangzhou.core.config import Config
from agent_hangzhou.engine.runner import run_once
from agent_hangzhou.engine.simulation import Simulation
from agent_hangzhou.engine.scenarios import build_config
from agent_hangzhou.mechanisms.choices import screen_score
from agent_hangzhou.mechanisms.matching import deferred_acceptance


class CorrectnessV2(unittest.TestCase):
    def test_initial_housing_capacity_for_reported_seeds(self):
        for seed in range(20261200, 20261230):
            with self.subTest(seed=seed):
                sim = Simulation(Config(n_talents=200, n_firms=16, seed=seed))
                sim.assert_invariants()
                for z in sim.city.zones.values():
                    self.assertLessEqual(len(z.occupants), z.housing_capacity)

    def test_closed_jobs_are_excluded_from_capacity(self):
        sim = Simulation(Config(n_talents=80, n_firms=8))
        firm = next(f for f in sim.firms.values() if f.vacancies)
        old_capacity = firm.capacity
        sim._close_jobs(firm, 1)
        self.assertEqual(firm.capacity, old_capacity - 1)
        self.assertEqual(firm.vacancies, len(firm.open_jobs()))
        sim.assert_invariants()

    def test_diagnostics_and_screening_do_not_advance_talent_rng(self):
        sim = Simulation(Config(n_talents=40, n_firms=8))
        states = {uid: i.rng.getstate() for uid, i in sim.talents.items()}
        deferred_acceptance(sim)
        job = next(iter(sim.jobs.values()))
        talent = next(iter(sim.talents.values()))
        firm = sim.firms[job.firm_id]
        score = screen_score(talent, job, firm, sim)
        self.assertEqual(score, screen_score(talent, job, firm, sim))
        self.assertEqual(states, {uid: i.rng.getstate() for uid, i in sim.talents.items()})

    def test_reject_unsupported_inputs(self):
        for n in (1, 3, 7, 2.5):
            with self.subTest(n_zones=n), self.assertRaises(ValueError):
                Simulation(Config(n_zones=n))
        with self.assertRaisesRegex(ValueError, "not implemented"):
            Simulation(Config(rent_subsidy_year=1200))

    def test_same_configuration_repeats_trajectory(self):
        for matching in ("sequential", "da"):
            cfg = Config(n_talents=80, n_firms=8, steps=4, matching=matching)
            first, rows_a = run_once(cfg)
            second, rows_b = run_once(cfg)
            self.assertEqual(rows_a, rows_b)
            self.assertEqual(first.fingerprint(), second.fingerprint())

    def test_extreme_population_and_jobs_preserve_constraints(self):
        cfg = Config(n_talents=60, n_firms=8, steps=5, job_slack=0,
                     inflow_per_month=100, p_out0=1, beta_out=0, p_out_unemp=1)
        sim = Simulation(cfg)
        for _ in range(cfg.steps):
            sim.reset_diag()
            sim.step()
            sim.assert_invariants()
            self.assertEqual(len(sim.jobs), 0)
            self.assertTrue(all(sim.talents[u].job_id is None for u in sim.active))

    def test_initial_job_supply_matches_requested_total(self):
        for talents, firms, slack in ((60, 6, 1.25), (200, 16, 1.25),
                                      (100, 9, 0), (30, 12, 0.15)):
            with self.subTest(talents=talents, firms=firms, slack=slack):
                sim = Simulation(Config(n_talents=talents, n_firms=firms, job_slack=slack))
                self.assertEqual(len(sim.jobs), int(talents * slack))
                self.assertEqual(sum(f.capacity for f in sim.firms.values()), len(sim.jobs))

    def test_invalid_config_values_fail_early(self):
        for overrides in ({"n_talents": -1}, {"n_firms": 0}, {"steps": 0},
                          {"seed": True}, {"job_slack": float("nan")},
                          {"commute_speed_kmh": 0}, {"matching": "random"},
                          {"omega_attr": (1, 2)}, {"p_move0": 2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                Simulation(Config(**overrides))
        with self.assertRaisesRegex(ValueError, "unknown configuration field"):
            build_config("base", n_talnets=100)

    def test_firm_processing_order_does_not_change_trajectory(self):
        # Reverse only firm iteration during the running phases, not initialization,
        # result hashing, talent settlement, or tie-breaking within a firm.
        cfg = Config(n_talents=200, n_firms=16, steps=12, seed=20261204)
        normal, reverse = Simulation(cfg), Simulation(cfg)
        # Exercise job creation, not just screening existing jobs.
        for sim in (normal, reverse):
            sim.cfg.g_expand = 0.8
            for firm in sim.firms.values():
                firm.state = "EXPANDING"
                firm.profit_margin = 0.5
        initial_jobs = len(normal.jobs)
        original_sorted = sorted
        for _ in range(cfg.steps):
            normal.reset_diag()
            normal.step()
            def reverse_firms(values, *args, **kwargs):
                result = original_sorted(values, *args, **kwargs)
                return list(reversed(result)) if values is reverse.firms else result
            reverse.reset_diag()
            with patch.object(simulation_module, "sorted", reverse_firms, create=True):
                reverse.step()
            self.assertEqual(normal.fingerprint(), reverse.fingerprint())
            for metric in ("employment_rate", "mean_commute_min", "open_jobs"):
                self.assertEqual(normal.metrics()[metric], reverse.metrics()[metric])
        self.assertGreater(len(normal.jobs), initial_jobs)
