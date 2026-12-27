import json
from math import exp, log

import pytest

from junctionrl.experiments.config import normalize
from junctionrl.experiments.exposure import (
    MAX_SCHEDULE_PAGE_LIMIT, _checkpoint_boundary, _checkpoints, _validation_selection, exposure,
    validation_schedule_page,
)
from junctionrl.experiments.presets import get_preset
from junctionrl.experiments.validation_schedule import selected_indices
from junctionrl.gui.adapter import validate_config


def _junction(*, episodes=2, every=1, steps=7, algorithm=None, duration=10, decision=3,
              history=None, policy_seeds=(7, 8), traffic_seeds=(10, 11),
              validation_seeds=(20, 21), reward="queue_pln"):
    validation = dict(traffic_seeds=list(validation_seeds))
    if history is not None:
        validation["history"] = history
    return normalize(dict(
        environment=dict(kind="junction", scenario="protected_cross", duration_s=duration, decision_s=decision,
                         reward=reward),
        algorithm=algorithm or dict(name="ppo", parameters=dict(n_steps=steps)),
        training=dict(episodes=episodes, checkpoint_every_episodes=every,
                      policy_seeds=list(policy_seeds), traffic_seeds=list(traffic_seeds)),
        validation=validation, evaluation=dict(traffic_seeds=[30, 31, 32]),
    ))


def test_partial_hold_overshoot_and_measurement_cost():
    result = exposure(_junction())
    assert result["episode"]["final_hold_s"] == 1
    assert result["episode"]["decisions"] == 4
    assert result["episode"]["traffic_warmup_s"] == 0
    assert result["checkpoints"]["boundaries"] == [
        dict(rollouts=1, decisions=7, completed_episodes=1, partial_episode_decisions=3),
        dict(rollouts=2, decisions=14, completed_episodes=3, partial_episode_decisions=2),
    ]
    train = result["training"]
    assert train["requested_decisions_per_learner"] == 8
    assert train["overshoot_decisions_per_learner"] == 6
    assert train["overshoot_episodes_per_learner"] == 1
    assert train["overshoot_simulated_s_per_learner"] == 16
    assert train["simulated_s_per_learner"] == 36
    assert train["total_simulated_s"] == 72
    assert train["repeated_requested_episodes_per_learner"] == 0
    assert train["repeated_completed_episodes_per_learner"] == 1
    assert result["validation"]["history_mode"] == "all"
    assert result["validation"]["history_every_episodes"] is None
    assert result["validation"]["selected_checkpoints_per_learner"] == 2
    assert result["validation"]["selected_checkpoint_episodes"] == [1, 3]
    assert result["validation"]["omitted_selected_checkpoints_per_learner"] == 0
    assert result["validation"]["final"] == dict(episodes=4, simulated_s=40, decisions=16)
    assert result["validation"]["retained_checkpoints"] == dict(episodes=8, simulated_s=80, decisions=32)
    assert result["validation"]["reused_final"] == dict(episodes=4, simulated_s=40, decisions=16)
    assert result["validation"]["additional_simulations"] == dict(episodes=4, simulated_s=40, decisions=16)
    assert result["validation"]["total_with_retained_checkpoints"] == dict(episodes=8, simulated_s=80, decisions=32)
    assert result["evaluation"]["total"] == dict(episodes=12, simulated_s=120, decisions=48)
    assert result["reward"]["decision_reward_units"] == "vehicles_per_second"
    assert result["learning"]["effective_batch_size"] == 7
    assert result["learning"]["training_calls_per_learner"] == 2
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_checkpoint_preview_matches_runner_threshold_rule():
    for episodes in range(1, 16):
        for every in range(1, 6):
            for per_episode in range(1, 6):
                for rollout in range(1, 12):
                    saved, decisions = 0, 0
                    expected = []
                    while saved < episodes:
                        decisions += rollout
                        completed, partial = divmod(decisions, per_episode)
                        next_target = min(episodes, (saved // every + 1) * every)
                        if completed >= next_target:
                            saved = completed
                            expected.append(dict(rollouts=decisions // rollout, decisions=decisions,
                                                 completed_episodes=completed, partial_episode_decisions=partial))
                    predicted = _checkpoints(episodes, every, per_episode, rollout)
                    assert predicted["count_per_learner"] == len(expected)
                    assert predicted["boundaries"] == expected[:9] + expected[max(9, len(expected) - 1):]


def test_workbench_warnings_explain_the_problem_and_link_to_the_fix():
    config = _junction()
    checked = validate_config(config)
    notes = {row["path"]: row["message"] for row in checked["warnings"]}
    assert "waits for 3 more decisions" in notes["training.checkpoint_every_episodes"]
    assert "multiple of 7 episodes" in notes["training.checkpoint_every_episodes"]
    assert "Set Batch size to 7" in notes["algorithm.parameters.batch_size"]
    assert "instead of 3" in notes["environment.decision_s"]
    details = {row["path"]: row["message"] for row in exposure(config)["warning_details"]}
    assert details["algorithm.parameters.batch_size"] == notes["algorithm.parameters.batch_size"]
    assert "3 episodes with 2 training traffic seeds" in details["training.traffic_seeds"]
    assert "enter at least 3 distinct seeds" in details["training.traffic_seeds"]

    config["training"].update(episodes=7, checkpoint_every_episodes=7, traffic_seeds=list(range(10, 17)))
    config["algorithm"]["parameters"]["batch_size"] = 7
    checked = validate_config(config)
    assert [row["path"] for row in checked["warnings"]] == ["environment.decision_s"]
    remaining = {row["path"] for row in exposure(checked["config"])["warning_details"]}
    assert remaining == {"environment.reward"}


def test_large_budget_checkpoint_preview_is_bounded():
    result = exposure(_junction(episodes=10**12, steps=4))
    checkpoints = result["checkpoints"]
    assert checkpoints["count_per_learner"] == 10**12
    assert len(checkpoints["boundaries"]) == 10
    assert checkpoints["boundaries"][-1]["completed_episodes"] == 10**12
    assert checkpoints["omitted_boundaries_per_learner"] == 10**12 - 10


@pytest.mark.parametrize("episodes, starts, gradients, calls, warmup", [
    (1, 4, 1, 0, 4), (1, 128, 1, 0, 4), (2, 4, 1, 1, 4),
    (2, 4, 0, 0, 4), (3, 4, -1, 2, 4),
])
def test_replay_uses_strict_warmup_and_update_gate(episodes, starts, gradients, calls, warmup):
    result = exposure(_junction(episodes=episodes, algorithm=dict(
        name="dqn", parameters=dict(learning_starts=starts, gradient_steps=gradients),
    )))
    learning = result["learning"]
    assert learning["rollout_decisions"] == 4
    assert learning["training_calls_per_learner"] == calls
    assert learning["zero_training_calls_possible"] == (calls == 0)
    assert learning["collected_warmup_decisions_per_learner"] == warmup
    assert learning["first_eligible_training_boundary_decisions"] == (4 * (starts // 4 + 1) if gradients else None)
    assert learning["effective_batch_size"] == 32


def test_discount_link_and_research_preset():
    result = exposure(get_preset("research"))
    assert result["discount"]["gamma_per_decision"] == pytest.approx(exp(-9 / 300))
    assert result["discount"]["half_life_s_at_full_hold"] == pytest.approx(300 * log(2))
    assert result["discount"]["within_hold_exponential_time_constant_s"] == 300
    assert result["reward"]["first_sample_discount_exponent"] == 0
    assert result["training"]["learners"] == 3
    assert result["validation"]["retained_checkpoints"]["episodes"] == 48


@pytest.mark.parametrize("gamma, status", [(0, "instant"), (1, "infinite")])
def test_discount_boundaries_serialize_without_nonfinite_numbers(gamma, status):
    config = _junction(algorithm=dict(name="ppo", parameters=dict(n_steps=7, gamma=gamma)))
    discount = exposure(config)["discount"]
    assert discount["half_life_s_at_full_hold"] is None
    assert discount["half_life_status"] == status
    json.dumps(discount, allow_nan=False)


def test_action_dependent_cadence_leaves_decisions_and_retained_cost_unknown():
    config = _junction()
    config["environment"] = dict(kind="single_cross", scenario="single_cross", duration_s=10, reward="queue_sum")
    result = exposure(normalize(config))
    assert result["episode"]["decisions"] is None
    assert result["episode"]["decision_upper_bound"] == 4
    assert result["checkpoints"]["boundaries"] is None
    assert result["training"]["simulated_s_per_learner"] is None
    assert result["validation"]["final"] == dict(episodes=4, simulated_s=40, decisions=None)
    assert result["validation"]["retained_checkpoints"]["episodes"] is None
    assert result["evaluation"]["total"]["simulated_s"] == 120
    assert result["discount"]["gamma_per_simulated_second_at_full_hold"] is None
    assert result["reward"]["decision_reward_units"] == "vehicles"


def test_corridor_fixed_reference_has_no_learner_decision_count():
    config = _junction()
    config["environment"] = dict(kind="corridor", scenario="pair", duration_s=10, reward="network")
    result = exposure(normalize(config))
    assert result["episode"]["decisions"] == 4
    assert result["evaluation"]["learned"]["decisions"] == 24
    assert result["evaluation"]["baselines"]["fixed"]["decisions"] is None
    assert result["evaluation"]["baselines"]["queue"]["decisions"] == 12
    assert result["evaluation"]["total"] == dict(episodes=12, simulated_s=120, decisions=None)


def test_validation_schedule_uses_actual_rounded_checkpoints_and_reuses_final():
    # 12 decisions/ep, PPO rollout 32, 23 requested, save every 5 -> checkpoints 5, 10, 16, 21, 24.
    config = _junction(
        episodes=23, every=5, steps=32, duration=36, decision=3,
        history=dict(mode="periodic", every_episodes=10),
        policy_seeds=(11, 12), traffic_seeds=list(range(100, 124)), validation_seeds=(201, 202),
        reward="queue_sum",
    )
    result = exposure(config)
    assert [row["completed_episodes"] for row in result["checkpoints"]["boundaries"]] == [5, 10, 16, 21, 24]
    val = result["validation"]
    assert val["history_mode"] == "periodic"
    assert val["history_every_episodes"] == 10
    assert val["selected_checkpoints_per_learner"] == 3
    assert val["selected_checkpoint_episodes"] == [10, 21, 24]
    assert val["omitted_selected_checkpoints_per_learner"] == 0
    assert val["final"]["episodes"] == 4
    assert val["retained_checkpoints"]["episodes"] == 12
    assert val["reused_final"]["episodes"] == 4
    assert val["additional_simulations"]["episodes"] == 8
    assert val["total_with_retained_checkpoints"]["episodes"] == 12


def test_validation_schedule_final_only_and_1500_episode_periodic_budget():
    final_only = exposure(_junction(
        episodes=6, every=2, steps=6, duration=108, decision=9,
        history=dict(mode="final"), policy_seeds=(11,),
        traffic_seeds=list(range(101, 107)), validation_seeds=(23,), reward="queue_sum",
    ))
    val = final_only["validation"]
    assert val["history_mode"] == "final"
    assert val["selected_checkpoints_per_learner"] == 1
    assert val["selected_checkpoint_episodes"] == [6]
    assert val["retained_checkpoints"]["episodes"] == 1
    assert val["reused_final"]["episodes"] == 1
    assert val["additional_simulations"]["episodes"] == 0
    assert val["total_with_retained_checkpoints"]["episodes"] == 1

    # 1,500 episodes saved every 5, validated every 50, 1 learner, 3 validation seeds -> 30 points, 90 total, 87 new.
    large = exposure(_junction(
        episodes=1500, every=5, steps=100, duration=900, decision=9,
        history=dict(mode="periodic", every_episodes=50), policy_seeds=(11,),
        traffic_seeds=list(range(1000, 2500)), validation_seeds=(501, 502, 503), reward="queue_sum",
    ))
    assert large["checkpoints"]["count_per_learner"] == 300
    lval = large["validation"]
    assert lval["selected_checkpoints_per_learner"] == 30
    assert len(lval["selected_checkpoint_episodes"]) == 10
    assert lval["selected_checkpoint_episodes"][:3] == [50, 100, 150]
    assert lval["selected_checkpoint_episodes"][-1] == 1500
    assert lval["omitted_selected_checkpoints_per_learner"] == 20
    assert lval["final"]["episodes"] == 3
    assert lval["retained_checkpoints"]["episodes"] == 90
    assert lval["reused_final"]["episodes"] == 3
    assert lval["additional_simulations"]["episodes"] == 87
    assert lval["total_with_retained_checkpoints"]["episodes"] == 90


def test_large_budget_periodic_closed_form_matches_selected_indices(monkeypatch):
    from junctionrl.experiments import exposure as exposure_mod

    for episodes in (1, 5, 11, 23, 30):
        for every in (1, 2, 5):
            for mult in (1, 2, 3):
                every_m = every * mult
                training = dict(episodes=episodes, checkpoint_every_episodes=every)
                history = dict(mode="periodic", every_episodes=every_m)
                for per_episode in (1, 4, 12):
                    for rollout in (1, 3, 7, 16, 32):
                        checkpoints = _checkpoints(episodes, every, per_episode, rollout)
                        count = checkpoints["count_per_learner"]
                        completed = [
                            _checkpoint_boundary(i, episodes, every, per_episode, rollout)["completed_episodes"]
                            for i in range(1, count + 1)
                        ]
                        chosen = selected_indices(training, history, completed)
                        expected_preview = [completed[i] for i in (chosen[:9] + ([chosen[-1]] if len(chosen) > 9 else []))]
                        # Exercise the O(1) large-budget branch directly.
                        monkeypatch.setattr(exposure_mod, "_EXACT_SELECTION_LIMIT", 0)
                        mode, every_out, sel_count, preview, omitted = _validation_selection(
                            training, history, checkpoints, per_episode, rollout,
                        )
                        assert (mode, every_out) == ("periodic", every_m)
                        assert sel_count == len(chosen)
                        assert preview == expected_preview
                        assert omitted == len(chosen) - len(expected_preview)

    # Huge budget stays O(1) with periodic history too.
    huge = exposure(_junction(
        episodes=10**12, every=5, steps=4, history=dict(mode="periodic", every_episodes=50),
    ))
    assert huge["validation"]["selected_checkpoints_per_learner"] == 2 * 10**10
    assert len(huge["validation"]["selected_checkpoint_episodes"]) == 10
    assert huge["validation"]["selected_checkpoint_episodes"][-1] == 10**12


def test_single_cross_final_only_knows_zero_additional_simulations():
    config = _junction(history=dict(mode="final"))
    config["environment"] = dict(kind="single_cross", scenario="single_cross", duration_s=10, reward="queue_sum")
    result = exposure(normalize(config))
    val = result["validation"]
    assert val["history_mode"] == "final"
    assert val["selected_checkpoints_per_learner"] == 1
    assert val["additional_simulations"] == dict(episodes=0, simulated_s=0, decisions=None)
    assert val["reused_final"] == val["final"]
    assert val["total_with_retained_checkpoints"] == val["final"]


def test_demo_carryover_rollout_and_checkpoint_warnings_are_actionable():
    # Built-in presets stay free of short-rollout and high-validation warnings.
    for preset in ("demo", "research", "tempe_i744"):
        paths = {row["path"] for row in exposure(get_preset(preset))["warning_details"]}
        assert "algorithm.parameters.n_steps" not in paths
        assert "validation.history" not in paths
        assert "training.checkpoint_every_episodes" not in paths

    # Scaling demo overrides (n_steps=6, batch_size=6, save every 2) to 200 x 3600s episodes warns clearly.
    scaled = _junction(
        episodes=200, every=2, steps=6, duration=3600, decision=6,
        algorithm=dict(name="ppo", parameters=dict(n_steps=6, batch_size=6)),
        policy_seeds=(11,), traffic_seeds=list(range(100, 300)), validation_seeds=(401,), reward="average_speed",
    )
    details = {row["path"]: row["message"] for row in exposure(scaled)["warning_details"]}
    assert "algorithm.parameters.n_steps" in details
    assert "36 s of traffic" in details["algorithm.parameters.n_steps"]
    assert "20,000 updates" in details["algorithm.parameters.n_steps"]
    assert "validation.history" in details
    assert "100 checkpoints" in details["validation.history"]
    assert "99 additional validation simulations" in details["validation.history"]

    # Switching history to final clears validation.history but still notes 100 saved checkpoints.
    scaled["validation"]["history"] = dict(mode="final")
    details_final = {row["path"]: row["message"] for row in exposure(normalize(scaled))["warning_details"]}
    assert "validation.history" not in details_final
    assert "training.checkpoint_every_episodes" in details_final
    assert "100 checkpoints" in details_final["training.checkpoint_every_episodes"]

    # Raising n_steps/batch_size and checkpoint interval clears both warnings.
    scaled["algorithm"]["parameters"].update(n_steps=128, batch_size=32)
    scaled["training"]["checkpoint_every_episodes"] = 20
    scaled["validation"]["history"] = dict(mode="periodic", every_episodes=40)
    details_clean = {row["path"]: row["message"] for row in exposure(normalize(scaled))["warning_details"]}
    assert not {"algorithm.parameters.n_steps", "validation.history", "training.checkpoint_every_episodes"} & details_clean.keys()

    # A2C default n_steps=16 does not trigger the PPO/TRPO short-rollout warning.
    a2c_cfg = _junction(
        episodes=10, every=5, duration=900, decision=6,
        algorithm=dict(name="a2c", parameters=dict(n_steps=16)),
        policy_seeds=(11,), traffic_seeds=list(range(100, 110)), validation_seeds=(401,), reward="queue_sum",
    )
    a2c_paths = {row["path"] for row in exposure(a2c_cfg)["warning_details"]}
    assert "algorithm.parameters.n_steps" not in a2c_paths


def test_validation_schedule_page_paginates_truncated_rounded_and_huge_plans():
    # QA rounded periodic plan: 10, 21, 24.
    rounded = _junction(
        episodes=23, every=5, steps=32, duration=36, decision=3,
        history=dict(mode="periodic", every_episodes=10),
        policy_seeds=(11, 12), traffic_seeds=list(range(100, 124)), validation_seeds=(201, 202),
        reward="queue_sum",
    )
    p1 = validation_schedule_page(rounded, offset=0, limit=2)
    assert p1 == dict(
        history_mode="periodic", history_every_episodes=10, cadence="fixed",
        exact=True, reason=None, saved_checkpoints_per_learner=5,
        total=3, offset=0, limit=2, episodes=[10, 21], has_more=True, next_offset=2,
    )
    p2 = validation_schedule_page(rounded, offset=2, limit=2)
    assert p2["episodes"] == [24] and not p2["has_more"] and p2["next_offset"] is None
    p3 = validation_schedule_page(rounded, offset=5, limit=2)
    assert p3["episodes"] == [] and not p3["has_more"] and p3["next_offset"] is None

    # Truncated 1,500-episode plan (30 scheduled points) walks cleanly across bounded pages.
    truncated = _junction(
        episodes=1500, every=5, steps=100, duration=900, decision=9,
        history=dict(mode="periodic", every_episodes=50), policy_seeds=(11,),
        traffic_seeds=list(range(1000, 2500)), validation_seeds=(501, 502, 503), reward="queue_sum",
    )
    collected, offset = [], 0
    while True:
        page = validation_schedule_page(truncated, offset=offset, limit=12)
        assert len(page["episodes"]) <= 12
        collected.extend(page["episodes"])
        if not page["has_more"]:
            assert page["next_offset"] is None
            break
        offset = page["next_offset"]
    assert collected == list(range(50, 1501, 50))

    # Final-only and all modes.
    final_only = _junction(
        episodes=6, every=2, steps=6, duration=108, decision=9,
        history=dict(mode="final"), policy_seeds=(11,),
        traffic_seeds=list(range(101, 107)), validation_seeds=(23,), reward="queue_sum",
    )
    assert validation_schedule_page(final_only)["episodes"] == [6]
    assert validation_schedule_page(final_only, offset=1)["episodes"] == []

    all_mode = _junction(
        episodes=30, every=2, steps=4, duration=10, decision=3,
        policy_seeds=(11,), traffic_seeds=list(range(100, 130)), validation_seeds=(401,), reward="queue_sum",
    )
    all_p1 = validation_schedule_page(all_mode, offset=0, limit=10)
    all_p2 = validation_schedule_page(all_mode, offset=10, limit=10)
    assert all_p1["episodes"] + all_p2["episodes"] == list(range(2, 31, 2))
    assert not all_p2["has_more"]

    # Huge budget (no arbitrary study cap) resolves arbitrary page in O(limit).
    huge = _junction(episodes=10**12, every=5, steps=4, history=dict(mode="periodic", every_episodes=50))
    huge_page = validation_schedule_page(huge, offset=10**9, limit=5)
    assert huge_page["exact"] is True
    assert huge_page["total"] == 2 * 10**10
    assert huge_page["episodes"] == [50 * (10**9 + k) for k in range(1, 6)]
    assert huge_page["has_more"] is True and huge_page["next_offset"] == 10**9 + 5
    assert json.loads(json.dumps(huge_page, allow_nan=False)) == huge_page


def test_validation_schedule_page_uncertain_cadence_and_bounds():
    for history, expected_total in ((None, None), (dict(mode="final"), 1)):
        cfg = _junction(history=history)
        cfg["environment"] = dict(kind="single_cross", scenario="single_cross", duration_s=10, reward="queue_sum")
        page = validation_schedule_page(normalize(cfg))
        assert page["exact"] is False
        assert page["cadence"] == "action_dependent"
        assert page["episodes"] is None
        assert page["total"] == expected_total
        assert page["reason"] and not page["has_more"] and page["next_offset"] is None

    valid = _junction()
    for kwargs in (
        dict(offset=-1), dict(offset=True), dict(offset=1.5),
        dict(limit=0), dict(limit=MAX_SCHEDULE_PAGE_LIMIT + 1), dict(limit=False),
    ):
        with pytest.raises(ValueError):
            validation_schedule_page(valid, **kwargs)


def test_validation_schedule_page_matches_exposure_preview(monkeypatch):
    from junctionrl.experiments import exposure as exposure_mod

    configs = [
        _junction(episodes=6, every=2, steps=6, duration=108, decision=9,
                  history=dict(mode="final"), reward="queue_sum"),
        _junction(episodes=30, every=2, steps=7, duration=10, decision=3,
                  history=dict(mode="all"), reward="queue_sum"),
        _junction(episodes=23, every=5, steps=32, duration=36, decision=3,
                  history=dict(mode="periodic", every_episodes=10), reward="queue_sum"),
        _junction(episodes=1500, every=5, steps=100, duration=900, decision=9,
                  history=dict(mode="periodic", every_episodes=50), reward="queue_sum"),
        # Rollout spans periodic interval (rollout >= every_m * per_episode).
        _junction(episodes=25, every=1, steps=20, duration=10, decision=3,
                  history=dict(mode="periodic", every_episodes=2), reward="queue_sum"),
    ]
    for limit_override in (None, 0):
        if limit_override is not None:
            monkeypatch.setattr(exposure_mod, "_EXACT_SELECTION_LIMIT", limit_override)
        for cfg in configs:
            summary = exposure(cfg)
            val = summary["validation"]
            collected, offset = [], 0
            while True:
                page = validation_schedule_page(cfg, offset=offset, limit=7)
                assert page["exact"] is True
                assert page["history_mode"] == val["history_mode"]
                assert page["history_every_episodes"] == val["history_every_episodes"]
                assert page["saved_checkpoints_per_learner"] == summary["checkpoints"]["count_per_learner"]
                assert page["total"] == val["selected_checkpoints_per_learner"]
                collected.extend(page["episodes"])
                if not page["has_more"]:
                    break
                offset = page["next_offset"]
            assert len(collected) == val["selected_checkpoints_per_learner"]
            expected_preview = collected[:9] + ([collected[-1]] if len(collected) > 9 else [])
            assert expected_preview == val["selected_checkpoint_episodes"]

    # Huge budget matches preview endpoints on the large-plan closed form without full enumeration.
    huge = _junction(episodes=10**12, every=5, steps=7, duration=10, decision=3,
                     history=dict(mode="periodic", every_episodes=50), reward="queue_sum")
    huge_val = exposure(huge)["validation"]
    first_nine = validation_schedule_page(huge, offset=0, limit=9)
    last_one = validation_schedule_page(huge, offset=huge_val["selected_checkpoints_per_learner"] - 1, limit=1)
    assert first_nine["total"] == huge_val["selected_checkpoints_per_learner"]
    assert first_nine["episodes"] + last_one["episodes"] == huge_val["selected_checkpoint_episodes"]
    assert last_one["has_more"] is False and last_one["next_offset"] is None
