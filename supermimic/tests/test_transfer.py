"""Small deterministic regressions for chuquan handoff calibration."""

from pathlib import Path

import numpy as np
import torch

from supermimic.transfer.population import load_actor
from supermimic.transfer.search import ordering, peak_cost, perturb, report
from supermimic.transfer.sim import Profile, Scenario, blend, conditions, sha, validation_cases

PROFILE = Path(__file__).resolve().parents[2] / "transfer"


def test_actual_handoffs_and_controller_timing():
  p = Profile(PROFILE)
  assert p.entries.shape == (3, 100)
  np.testing.assert_allclose(p.entries[:, 0], [-0.01066736635, -0.05158515, 0], atol=1e-7)
  np.testing.assert_allclose(p.entries[:2, 36], [0.19409881, 0.17545696], atol=1e-7)
  assert np.linalg.norm(p.entries[0, 42:71]) > 1
  assert np.all(p.entries[2, 36:71] == 0)
  np.testing.assert_allclose([blend(i) for i in range(4)], [7 / 27, 20 / 27, 1, 1])
  assert p.goal.shape == (151, 580)
  np.testing.assert_allclose(p.goal[0, :29], p.q[0])


def test_curriculum_uses_known_failure_and_not_push_assisted_peaks():
  initial = conditions(np.random.default_rng(42), 0.0)
  full = conditions(np.random.default_rng(42), 1.0)
  assert len(initial) == len(full)
  assert full[:2] == [Scenario(0), Scenario(1)]
  assert all(s.speed == 0 for s in full if s.score_force)
  assert any(s.angle == 135 and s.frame == 73 and s.speed == 1 for s in full)
  assert any(s.angle == 225 and s.speed > 0 for s in full)
  assert sum(s.speed for s in full) > sum(s.speed for s in initial)
  assert max(s.speed for s in full) <= 1
  cost = peak_cost(np.array([0.0, 2.56, 3.05, 3.3, 4.5]))
  assert cost[2] < cost[1] < cost[0] and cost[2] < cost[3] < cost[4]


def test_even_a_single_loss_of_balance_outranks_force_error():
  assert ordering(dict(failures=0, misses=0, within=0, loss=3.0)) < ordering(
    dict(failures=1, misses=0, within=2, loss=0.1)
  )
  assert ordering(dict(failures=0, misses=0, within=2, loss=0.2)) < ordering(
    dict(failures=0, misses=0, within=1, loss=0.1)
  )


def test_antithetic_sampling():
  x = perturb(np.random.default_rng(9), 6, (29, 6))
  assert x.shape == (12, 29, 6)
  np.testing.assert_array_equal(x[:6], -x[6:])


def test_bundled_transfer_files_and_reference():
  p = Profile(PROFILE)
  assert sha(PROFILE.parent / "motions/chuquan_1209.npz") == p.meta["source_motion_sha256"]
  assert sha(PROFILE / "actor_009000.pt") == p.meta["actor_sha256"]
  assert (
    sha(PROFILE / "actor_00064.pt")
    == "db419a44d2081b3c4ce3b7b24dc5f9e171f43041e8637d833d34f9522a44dd7c"
  )
  for file, digest in p.meta["scene_files"].items():
    assert sha(PROFILE / "assets/supermimic_g1" / file) == digest
  for path in PROFILE.rglob("*"):
    if path.is_symlink():
      assert path.resolve(strict=True).is_relative_to(PROFILE.parent)
  assert len(validation_cases()) == 25


def test_only_decoder_output_weights_changed():
  old = load_actor(PROFILE / "actor_009000.pt", "cpu").state_dict()
  best = load_actor(PROFILE / "actor_00064.pt", "cpu").state_dict()
  assert old.keys() == best.keys()
  assert [key for key in old if not torch.equal(old[key], best[key])] == ["decoder.12.weight"]


def test_transfer_ranks_and_scores_the_requested_load():
  hits = np.array([1.9, 2.05, 2.25, 3.1])
  assert peak_cost(hits, target_kgf=2.0).argmin() == 1
  assert peak_cost(hits, target_kgf=3.0).argmin() == 3
  data = {name: np.zeros(2) for name in ["failed", "half", "end", "high", "low", "rmse"]}
  data["peak"] = np.array([2.0, 2.2])
  result = report([Scenario(0), Scenario(1)], [0.0], data, target_kgf=2)
  assert result["within"] == 2
  assert result["target_band_kgf"] == [2.0, 2.2]
