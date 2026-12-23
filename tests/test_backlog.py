"""Tests for the held-backlog clocks (decision D24, issue #94)."""

import json

import pytest

import backlog
from backlog import BacklogHolds, CycleEvidence
from notify import cleared_message, held_message

HOUR = 3600.0
THRESHOLD = 3 * HOUR


def evidence(passed=(), **failing):
    """One cycle's evidence: route=[threads] that failed, and the routes something
    else got through; as a dict, `passed` names the threads that did."""
    ev = CycleEvidence()
    for route in passed:
        for tid in passed[route] if isinstance(passed, dict) else ["another"]:
            ev.passed(route, tid)
    for route, threads in failing.items():
        for tid in threads:
            ev.hold(route, tid, RuntimeError("x"))
    return ev


def run(holds, cycle, start, seconds, step=60.0):
    """Observe the same cycle every `step` for `seconds`; returns the end time."""
    now = start
    while now <= start + seconds:
        holds.observe(cycle() if callable(cycle) else cycle, now)
        now += step
    return now - step


class TestHoldClock:
    def test_due_once_two_threads_have_been_held_for_the_threshold(self):
        holds = BacklogHolds()
        cycle = evidence(cloud=["a", "b"])
        run(holds, cycle, 0.0, THRESHOLD - 60)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD - 60) == []
        holds.observe(cycle, THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["cloud"]

    def test_mail_passing_another_way_does_not_reset_the_clock(self):
        """2026-12-16 to 2026-12-22: VIP mail skips the sender check and newsletters
        have their own provider, so both kept succeeding while every other thread
        failed. Neither says anything about the provider that refused."""
        holds = BacklogHolds()
        run(
            holds,
            evidence(passed=["fetch", "person_label", "grading", "sink", "label_write"],
                     cloud=["a", "b"]),
            0.0, THRESHOLD,
        )
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["cloud"]

    def test_mail_leaving_the_page_does_not_reset_the_clock(self):
        """The poll returns the newest page only, and Brian also files mail by hand:
        the threads that fail are different ones from hour to hour."""
        holds = BacklogHolds()
        for i in range(181):
            holds.observe(evidence(cloud=[f"t{i // 30}"]), i * 60.0)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["cloud"]

    def test_an_answer_on_the_same_route_clears_it(self):
        holds = BacklogHolds()
        end = run(holds, evidence(cloud=["a", "b"]), 0.0, THRESHOLD - 60)
        holds.observe(evidence(passed=["cloud"]), end + 60)
        run(holds, evidence(cloud=["a", "b"]), end + 120, THRESHOLD - 60)
        assert holds.due(THRESHOLD, HOUR, end + THRESHOLD) == []

    def test_a_flaky_provider_that_serves_each_thread_in_the_end_is_not_a_hold(self):
        """A rate limit under load fails somebody every cycle, but not the same
        somebody for hours: the clock follows the threads still failing."""
        holds = BacklogHolds()
        for i in range(600):
            holds.observe(
                evidence(passed={"cloud": [f"t{i - 1}"]}, cloud=[f"t{i}", f"t{i + 1}"]), i * 60.0
            )
            assert holds.due(THRESHOLD, HOUR, i * 60.0) == []

    def test_a_provider_that_answers_almost_nobody_is_a_hold(self):
        """One request in a hundred gets through. The page shows other threads each
        time, so the held ones are mostly not among this cycle's failures."""
        holds = BacklogHolds()
        for i in range(181):
            passed = {"cloud": [f"lucky{i}"]} if i % 10 == 0 else {}
            holds.observe(evidence(passed=passed, cloud=[f"t{i % 40}", f"t{i % 40 + 1}"]), i * 60.0)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["cloud"]

    def test_threads_that_keep_failing_beside_answered_ones_are_a_hold(self):
        """Some requests answered, but these two never: 'whatever the error is'."""
        holds = BacklogHolds()
        run(holds, evidence(passed=["person_label"], person_label=["a", "b"]), 0.0, THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["person_label"]

    def test_one_thread_failing_while_the_route_answers_others_is_not_shared(self):
        """That is the single-thread masquerade, which has its own ERROR line (D5)."""
        holds = BacklogHolds()
        run(holds, evidence(passed=["cloud"], cloud=["poison"]), 0.0, 5 * THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, 5 * THRESHOLD) == []

    def test_a_lone_thread_waits_for_a_second_one(self):
        """Overnight a single failing thread cannot be told from a poison one."""
        holds = BacklogHolds()
        end = run(holds, evidence(cloud=["a"]), 0.0, 2 * THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, end) == []
        holds.observe(evidence(cloud=["a", "b"]), end + 60)
        assert holds.due(THRESHOLD, HOUR, end + 60) == ["cloud"]

    @pytest.mark.parametrize("route", ["poll", "sink", "grading"])
    def test_routes_where_one_failure_is_enough(self, route):
        holds = BacklogHolds()
        run(holds, evidence(**{route: ["only"]}), 0.0, THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == [route]

    def test_quiet_hours_do_not_count_as_held(self):
        """One hiccup at night, an empty inbox, another hiccup in the morning."""
        holds = BacklogHolds()
        holds.observe(evidence(cloud=["a", "b"]), 0.0)
        end = run(holds, evidence(passed=["poll"]), 60.0, 10 * HOUR)
        holds.observe(evidence(cloud=["c", "d"]), end + 60)
        assert holds.due(THRESHOLD, HOUR, end + 60) == []

    def test_a_long_gap_and_a_clock_step_back_are_not_credited(self):
        holds = BacklogHolds()
        holds.observe(evidence(cloud=["a", "b"]), 100 * HOUR)
        holds.observe(evidence(cloud=["a", "b"]), 200 * HOUR)
        holds.observe(evidence(cloud=["a", "b"]), 0.0)
        assert holds.due(THRESHOLD, HOUR, 0.0) == []

    def _announced(self, *threads):
        holds = BacklogHolds()
        for i in range(181):
            holds.observe(evidence(cloud=list(threads)), i * 60.0)
        holds.attempted("cloud", landed=True, now=THRESHOLD)
        return holds

    def test_an_announced_hold_is_not_cleared_while_one_of_its_threads_still_fails(self):
        holds = self._announced("a", "b")
        assert holds.observe(evidence(passed={"cloud": ["a"]}, cloud=["b"]), THRESHOLD + 60) == []
        cleared = holds.observe(evidence(passed={"cloud": ["b"]}), THRESHOLD + 120)
        assert [route for route, _seconds in cleared] == ["cloud"]

    def test_a_newcomer_failing_alone_does_not_keep_an_announced_hold_open(self):
        holds = self._announced("a", "b")
        cleared = holds.observe(evidence(passed={"cloud": ["a", "b"]}, cloud=["new"]), THRESHOLD + 60)
        assert [route for route, _seconds in cleared] == ["cloud"]

    def test_a_thread_that_stays_stuck_keeps_the_hold_open_through_a_later_outage(self):
        """The accepted cost: no second push for the outage, and no false clear before it."""
        holds = self._announced("a", "b")
        now = THRESHOLD
        for _ in range(300):
            now += 60
            assert holds.observe(evidence(passed={"cloud": ["other"]}, cloud=["b"]), now) == []
        for _ in range(300):
            now += 60
            assert holds.observe(evidence(cloud=["b", "c", "d"]), now) == []
        assert holds.due(THRESHOLD, HOUR, now) == []

    def test_a_cycle_longer_than_the_gap_limit_counts_in_full(self):
        """The daemon was at work the whole time: only the idle part of a gap can
        be a daemon that was not running."""
        holds = BacklogHolds()
        cycle = evidence(cloud=["a", "b"])
        holds.observe(cycle, 0.0, busy=2 * HOUR)
        holds.observe(cycle, 2 * HOUR + 60, busy=2 * HOUR)
        assert holds.due(THRESHOLD, HOUR, 2 * HOUR + 60) == []
        holds.observe(cycle, 4 * HOUR + 120, busy=2 * HOUR)
        assert holds.due(THRESHOLD, HOUR, 4 * HOUR + 120) == ["cloud"]

    def test_routes_have_separate_clocks(self):
        holds = BacklogHolds()
        run(holds, evidence(grading=["n"], passed=["cloud"]), 0.0, THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["grading"]


class TestAnnouncing:
    def _held(self):
        holds = BacklogHolds()
        end = run(holds, evidence(cloud=["a", "b"]), 0.0, THRESHOLD)
        return holds, end

    def test_an_announced_hold_is_not_due_again(self):
        holds, end = self._held()
        holds.attempted("cloud", end, landed=True)
        end = run(holds, evidence(cloud=["a", "b"]), end, 100 * HOUR)
        assert holds.due(THRESHOLD, HOUR, end) == []

    def test_a_failed_push_is_due_again_after_the_retry_interval(self):
        holds, end = self._held()
        holds.attempted("cloud", end, landed=False)
        holds.observe(evidence(cloud=["a", "b"]), end + 60)
        assert holds.due(THRESHOLD, HOUR, end + 60) == []
        assert holds.due(THRESHOLD, HOUR, end + HOUR) == ["cloud"]

    def test_clearing_an_announced_hold_is_reported_once_with_its_length(self):
        holds, end = self._held()
        holds.attempted("cloud", end, landed=True)
        assert holds.observe(evidence(cloud=["a", "b"]), end + 60) == []
        assert holds.observe(evidence(passed=["cloud"]), end + 120) == [
            ("cloud", THRESHOLD + 60)
        ]
        assert holds.observe(evidence(passed=["cloud"]), end + 180) == []

    def test_clearing_an_unannounced_hold_is_silent(self):
        holds = BacklogHolds()
        holds.observe(evidence(cloud=["a", "b"]), 0.0)
        assert holds.observe(evidence(passed=["cloud"]), 60.0) == []

    def test_a_hold_after_a_clear_is_a_new_event(self):
        holds, end = self._held()
        holds.attempted("cloud", end, landed=True)
        holds.observe(evidence(passed=["cloud"]), end + 60)
        end = run(holds, evidence(cloud=["a", "b"]), end + 120, THRESHOLD)
        assert holds.due(THRESHOLD, HOUR, end) == ["cloud"]

    def test_forgetting_a_functions_routes_is_silent(self):
        """A halted function is reported by its own halt push."""
        holds, end = self._held()
        holds.attempted("cloud", end, landed=True)
        holds.forget("email triage")
        assert holds.observe(evidence(passed=["cloud"]), end + 60) == []

    def test_forgetting_one_function_keeps_the_others_clock(self):
        holds = BacklogHolds()
        run(holds, evidence(grading=["n"], cloud=["a", "b"]), 0.0, THRESHOLD)
        holds.forget("email triage")
        assert holds.due(THRESHOLD, HOUR, THRESHOLD) == ["grading"]


class TestAcrossARestart:
    def test_the_clock_goes_on(self):
        holds = BacklogHolds()
        end = run(holds, evidence(cloud=["a", "b"]), 0.0, THRESHOLD - HOUR)
        again = BacklogHolds.from_state(json.loads(json.dumps(holds.to_state())))
        end = run(again, evidence(cloud=["a", "b"]), end + 300, HOUR - 300)
        assert again.due(THRESHOLD, HOUR, end) == ["cloud"]

    def test_an_announced_hold_stays_announced(self):
        holds = BacklogHolds()
        end = run(holds, evidence(cloud=["a", "b"]), 0.0, THRESHOLD)
        holds.attempted("cloud", end, landed=True)
        for _restart in range(20):
            holds = BacklogHolds.from_state(json.loads(json.dumps(holds.to_state())))
            end += 60
            assert holds.observe(evidence(cloud=["a", "b"]), end) == []
            assert holds.due(THRESHOLD, HOUR, end) == []
        assert [r for r, _s in holds.observe(evidence(passed=["cloud"]), end + 60)] == ["cloud"]

    @pytest.mark.parametrize(
        "state",
        [
            None, [], "x", {"cloud": 3}, {"nonsense": {}}, {"cloud": {}},
            {"cloud": {"threads": {"a": "x"}, "accrued": 0, "last_held_at": 0,
                        "announced_from": None}},
            {"cloud": {"threads": {"a": float("nan")}, "accrued": 0, "last_held_at": 0,
                        "announced_from": None}},
        ],
    )
    def test_an_unusable_state_is_refused(self, state):
        with pytest.raises(ValueError):
            BacklogHolds.from_state(state)


class TestMessages:
    @pytest.mark.parametrize("route", sorted(backlog.ROUTES))
    def test_every_route_reads_as_plain_words(self, route):
        title, body = held_message(backlog.ROUTES[route].label, ["RuntimeError"], 4, THRESHOLD)
        assert title == "email-labeler: mail is being held"
        assert backlog.ROUTES[route].label in body
        assert "3h 00m" in body

    def test_an_unknown_error_is_named_by_its_type_only(self):
        ev = CycleEvidence()
        ev.hold("cloud", "thread-900001", KeyError("Subject: Synthetic subject"))
        holds = BacklogHolds()
        holds.observe(ev, 0.0)
        _title, body = held_message("x", holds.causes("cloud"), 1, THRESHOLD)
        assert "KeyError" in body
        assert "Synthetic" not in body
        assert "900001" not in body

    def test_the_held_message_promises_no_second_message(self):
        """The clear is sent once, and not at all when the container is recreated
        or the function halts in between."""
        _title, body = held_message("x", ["RuntimeError"], 2, THRESHOLD)
        assert "follows" not in body

    def test_cleared_message(self):
        title, body = cleared_message(backlog.ROUTES["cloud"].label, THRESHOLD)
        assert title == "email-labeler: the failure has cleared"
        assert "3h 00m" in body
