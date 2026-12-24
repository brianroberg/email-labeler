"""The held-backlog push through the real poll loop (decision D24, issue #94).

A simulated inbox stands in for Gmail: mail arrives, `process_single_thread`
itself (not a stub) runs on it, and a thread leaves the inbox only when the
daemon labels it. Everything here is synthetic.
"""

import base64
import copy
import itertools
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import daemon
import newsletter
from daemon import load_config
from labeler import LabelManager
from proxy_client import (
    ProxyAuthError,
    ProxyError,
    ProxyForbiddenError,
    ProxyUnavailableError,
)

HOUR = 3600
DAY = 24 * HOUR
STEP = 600  # simulated seconds per poll cycle
LONG_STEP = 1800  # in the runs that last days; under backlog.MAX_GAP_SECONDS
RECIPIENT = "newsletters@example.org"
VIP = "vip@example.com"
AUTH_BODY = {"code": 401, "reason": "FAILED_TO_AUTH", "message": "failed to authenticate API key"}


class _Stop(BaseException):
    pass


class _Clock:
    """Stands in for the `time` module in daemon.py; advances only when told."""

    def __init__(self, now=1_700_000_000.0):
        self.now = now

    def time(self):
        return self.now

    def monotonic(self):
        return self.now


def _status(code, body):
    return httpx.Response(code, json=body, request=httpx.Request("POST", "https://x.example.com"))


def _answer(text):
    return _status(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def _healthy_cloud(t, prompt):
    if "Classify the sender" in prompt:
        return _answer("PERSON" if "person@" in prompt else "SERVICE")
    return _answer("FYI")


class World:
    """The daemon's surroundings. `cloud`, `local` and `grader` answer one request:
    each takes the simulated time and returns an httpx.Response or raises."""

    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.clock = _Clock()
        self.start = self.clock.now
        self.inbox: dict[str, dict] = {}
        self.labeled: list[str] = []
        self.set_aside: list[str] = []
        self.pushes: list[tuple[str, str]] = []
        self.ntfy_up = True
        self.cloud = _healthy_cloud
        self.local = lambda t, prompt: _answer("FYI")
        self.grader = lambda t, prompt: _answer("NO_STORIES")
        self.poll = lambda t: None
        self.verify = None  # the startup label check; None: fails as the poll does
        self.fetch = lambda t: None
        self.sink = lambda t: None
        self.write = lambda t: None
        self.arrivals = lambda t: []
        self.page = 10
        self.step = STEP
        self._n = 0
        self.overrides = {}

    def add(self, kind):
        self._n += 1
        tid = f"thread-{900000 + self._n}"
        sender = {"vip": VIP, "person": "person@example.com"}.get(kind, "service@example.com")
        to = RECIPIENT if kind.startswith("newsletter") else "me@example.com"
        self.inbox[tid] = {"id": tid, "messages": [{
            "id": f"m-{tid}", "threadId": tid, "internalDate": str(self._n), "snippet": kind,
            "labelIds": ["INBOX", f"id:agent/{kind.partition(' labeled ')[2]}"],
            "payload": {"headers": [
                {"name": "From", "value": sender}, {"name": "To", "value": to},
                {"name": "Subject", "value": f"SECRET-SUBJECT {kind}"},
                {"name": "Date", "value": "Mon, 1 Jan 2024 12:00:00 +0000"},
            ], "body": {"data": base64.urlsafe_b64encode(kind.encode()).decode()}},
        }]}
        return tid

    def _elapsed(self):
        return self.clock.now - self.start

    async def _post(self, url, headers=None, json=None):
        """Every LLM request, sorted by host to the model it is meant for."""
        model = getattr(self, httpx.URL(url).host.split(".")[0])
        return model(self._elapsed(), "\n".join(m["content"] for m in json["messages"]))

    async def run(self, seconds):
        """Start a daemon process on the current surroundings; stop after `seconds`."""
        mp, end = self.monkeypatch, self.clock.now + seconds
        config = copy.deepcopy(load_config())
        config["newsletter"]["recipient"] = RECIPIENT
        config["newsletter"]["output_file"] = str(self.tmp_path / "assessments.jsonl")
        config["daemon"]["healthcheck_file"] = str(self.tmp_path / "healthcheck")
        config["daemon"]["notify_state_file"] = str(self.tmp_path / "notify-state.json")
        config["daemon"].update(self.overrides)
        mp.setattr(daemon, "load_config", lambda: config)
        mp.setattr(daemon, "time", self.clock)

        mp.setenv("VIP_SENDERS", VIP)
        mp.delenv("NEWSLETTER_ONLY", raising=False)
        for var, host in (("CLOUD_LLM", "cloud"), ("MLX", "local"), ("NEWSLETTER_LLM", "grader")):
            mp.setenv(f"{var}_URL", f"https://{host}.example.com/v1")
            mp.setenv(f"{var}_API_KEY", "SECRET-KEY")
        http = MagicMock()
        http.__aenter__ = AsyncMock(return_value=SimpleNamespace(post=self._post))
        http.__aexit__ = AsyncMock(return_value=False)
        mp.setattr("llm_client.httpx.AsyncClient", lambda **kw: http)
        mp.setattr("retry.asyncio", SimpleNamespace(sleep=AsyncMock()))

        proxy = MagicMock(proxy_url="http://proxy.example.com")

        async def list_messages(q, max_results):
            for kind in self.arrivals(self._elapsed()):
                self.add(kind)
            fault = self.poll(self._elapsed())
            if fault:
                raise fault
            only_newsletters = f"to:{RECIPIENT}" in q
            newest = [
                t for t in reversed(self.inbox)
                if not only_newsletters
                or self.inbox[t]["messages"][0]["snippet"].startswith("newsletter")
            ][:self.page]
            return {"messages": [{"id": f"m-{t}", "threadId": t} for t in newest]}

        async def get_thread(tid):
            fault = self.fetch(self._elapsed())
            if fault:
                raise fault
            return copy.deepcopy(self.inbox[tid])

        async def modify_message(message_id, **kwargs):
            if "id:agent/attempted" in kwargs["add_label_ids"]:
                # Recorded, not raised: the daemon swallows a failing marker write.
                self.set_aside.append(message_id)
            fault = self.write(self._elapsed())
            if fault:
                raise fault
            tid = message_id.removeprefix("m-")
            thread = self.inbox.pop(tid, None)
            if thread:
                self.labeled.append(thread["messages"][0]["snippet"])
            return {}

        def write_assessment(*args, **kwargs):
            fault = self.sink(self._elapsed())
            if fault:
                raise fault
            return newsletter.write_assessment(*args, **kwargs)

        mp.setattr(daemon, "write_assessment", write_assessment)

        proxy.list_messages = AsyncMock(side_effect=list_messages)
        proxy.get_thread = AsyncMock(side_effect=get_thread)
        proxy.modify_message = AsyncMock(side_effect=modify_message)
        mp.setattr(daemon, "GmailProxyClient", MagicMock(return_value=proxy))

        def label_manager(proxy_client, config, write_sem):
            manager = LabelManager(proxy_client=proxy_client, config=config, write_sem=write_sem)
            manager.label_ids = _AnyLabel()

            async def verify_labels():
                fault = (self.verify or self.poll)(self._elapsed())
                if fault:
                    raise fault
                return []

            manager.verify_labels = verify_labels
            return manager

        mp.setattr(daemon, "LabelManager", label_manager)

        notifier = MagicMock(enabled=True)

        async def send(title, body, **kwargs):
            if self.ntfy_up:
                self.pushes.append((title, body))
            return self.ntfy_up

        notifier.send = AsyncMock(side_effect=send)
        mp.setattr(daemon.HaltNotifier, "from_env", classmethod(lambda cls: notifier))

        async def sleep(_seconds):
            self.clock.now += self.step
            if self.clock.now >= end:
                raise _Stop

        mp.setattr(daemon.asyncio, "sleep", sleep)
        try:
            await daemon.run_daemon()
        except _Stop:
            pass

    @property
    def waiting(self):
        return {thread["messages"][0]["snippet"] for thread in self.inbox.values()}

    @property
    def titles(self):
        return [title for title, _body in self.pushes]


class _AnyLabel(dict):
    def __missing__(self, key):
        return f"id:{key}"

    def __contains__(self, key):
        return True


HELD = "email-labeler: mail is being held"
CLEARED = "email-labeler: the failure has cleared"


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Every test of this file also asserts that no mail was set aside."""
    world = World(monkeypatch, tmp_path)
    yield world
    assert world.set_aside == []


def week_of_mail(t):
    """Service and personal mail all day, a VIP or a newsletter in between."""
    slot = int(t // LONG_STEP)
    kinds = []
    if t % LONG_STEP:
        return kinds
    if slot % 2 == 0:
        kinds.append("service")
    if slot % 3 == 0:
        kinds.append("person")
    if slot % 5 == 0:
        kinds.append("vip")
    if slot % 7 == 0:
        kinds.append("newsletter")
    return kinds


async def test_the_world_is_healthy_by_default(world):
    """Guards the simulation itself: with nothing broken, all mail is labeled."""
    world.arrivals = week_of_mail
    await world.run(DAY)
    assert world.inbox == {}
    assert len(world.labeled) > 40
    assert world.pushes == []


class TestTheWeekOf20261216:
    """Six days in which every sender check failed while VIP mail and
    newsletters went through: neither all failing nor quiet."""

    async def test_a_refused_key_gives_exactly_one_push(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.cloud = lambda t, prompt: _status(401, AUTH_BODY)
        await world.run(6 * DAY)

        assert world.titles == ["email-labeler halted: email triage"]
        # Function independence (D1): newsletters were graded all week, and none waits.
        assert world.labeled.count("newsletter") >= 40
        assert "newsletter" not in world.waiting
        # No service or personal mail was labeled, archived or set aside.
        assert not {"service", "person"} & set(world.labeled)

    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (404, {"error": "model not found"}),
            (503, {"error": "overloaded"}),
        ],
    )
    async def test_any_other_shared_failure_gives_exactly_one_push(self, world, status, body):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.cloud = lambda t, prompt: _status(status, body)
        await world.run(6 * DAY)

        assert world.titles == [HELD]
        assert "sender check" in world.pushes[0][1]
        # A mixture, as in that week: VIP mail and newsletters got their labels.
        assert len(world.labeled) >= 90
        assert set(world.labeled) == {"vip", "newsletter"}
        assert world.waiting == {"service", "person"}

    async def test_one_more_push_when_it_clears(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        healthy = world.cloud
        world.cloud = lambda t, prompt: (
            _status(404, {"error": "model not found"}) if t < 2 * DAY else healthy(t, prompt)
        )
        await world.run(3 * DAY)
        assert world.titles == [HELD, CLEARED]
        assert world.inbox == {}

    async def test_the_push_comes_at_the_configured_time(self, world):
        world.add("service")
        world.add("service")
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        await world.run(3 * HOUR)
        assert world.titles == []
        await world.run(STEP)
        assert world.titles == [HELD]


class TestWhatCountsAsEvidence:
    async def test_vip_mail_does_not_vouch_for_the_sender_check(self, world):
        """VIP mail skips that check. With one other thread waiting, a VIP success
        read as an answer would make it a lone poison thread and stop its clock."""
        world.add("service")
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        world.arrivals = lambda t: ["vip"] if t < 4 * HOUR else ["vip", "service"]
        await world.run(4 * HOUR + 2 * STEP)
        assert world.titles == [HELD]

    async def test_a_thread_the_attribution_blames_is_not_a_shared_cause(self, world):
        """It is on its way to agent/attempted (D5), here with a long way to go."""
        world.overrides = {"max_failures": 1000}
        world.add("newsletter")
        world.grader = lambda t, prompt: _status(404, {"error": "x"})
        world.arrivals = lambda t: ["service"]
        await world.run(5 * HOUR)
        assert world.waiting == {"newsletter"}
        assert world.pushes == []

    async def test_a_provider_that_answers_one_request_in_fifty_is_announced(self, world):
        requests = itertools.count(1)
        world.arrivals = lambda t: ["service"]
        world.cloud = lambda t, prompt: (
            _healthy_cloud(t, prompt) if next(requests) % 50 == 0 else _status(503, {"error": "x"})
        )
        await world.run(DAY)
        assert len(world.inbox) > 100
        assert world.titles == [HELD]

    @pytest.mark.parametrize("kind, surface, fault", [
        ("service", "fetch", ProxyUnavailableError("down")),
        ("service", "cloud", _status(503, {"error": "x"})),
        ("service", "cloud", TimeoutError()),
        ("person", "cloud", _status(503, {"error": "x"})),
        ("person", "local", _status(404, {"error": "x"})),
        ("newsletter", "grader", _status(503, {"error": "x"})),
        ("newsletter", "sink", OSError("read-only")),
        ("service", "write", ProxyUnavailableError("down")),
        ("person", "write", ProxyUnavailableError("down")),
        ("service labeled fyi", "write", ProxyUnavailableError("down")),
        ("service labeled needs-response", "write", ProxyUnavailableError("down")),
        ("newsletter", "write", ProxyUnavailableError("down")),
    ], ids=lambda value: value if isinstance(value, str) else type(value).__name__)
    async def test_each_step_is_announced_and_cleared(self, world, kind, surface, fault):
        """Two threads wait from the start; the fault ends while two more, which
        never saw it, arrive: one push each way, whatever step it stopped."""
        world.add(kind)
        world.add(kind)
        healthy = getattr(world, surface)

        def failing(t, *prompt):
            if t >= 4 * HOUR:
                return healthy(t, *prompt)
            if isinstance(fault, Exception) and prompt:
                raise fault
            return fault

        setattr(world, surface, failing)
        await world.run(6 * HOUR)
        assert world.titles == [HELD, CLEARED]
        assert world.inbox == {}

    async def test_one_stuck_newsletter_among_siblings_graded_every_cycle_is_its_own_problem(
        self, world
    ):
        world.add("newsletter")
        world.arrivals = lambda t: ["newsletter-ok"]
        world.grader = lambda t, prompt: (
            _answer("NO_STORIES") if "newsletter-ok" in prompt else _status(503, {"error": "x"})
        )
        await world.run(8 * HOUR)
        assert world.titles == []
        assert world.waiting == {"newsletter"}

    async def test_the_hours_come_from_the_config(self, world):
        world.overrides = {"held_backlog_push_seconds": HOUR}
        world.add("service")
        world.add("service")
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        await world.run(HOUR + 3 * STEP)
        assert world.titles == [HELD]

    async def test_one_stuck_newsletter_beside_graded_ones_is_announced_once(self, world):
        """A 503 for this one only: never struck (D5), and it never moves."""
        world.add("newsletter")
        world.step = LONG_STEP
        world.arrivals = lambda t: ["newsletter-ok"] if t and t % (6 * HOUR) == 0 else []
        world.grader = lambda t, prompt: (
            _answer("NO_STORIES") if "newsletter-ok" in prompt else _status(503, {"error": "x"})
        )
        await world.run(3 * DAY)
        assert world.titles == [HELD]
        assert world.waiting == {"newsletter"}
        assert len(world.labeled) >= 10

    async def test_requests_that_wait_for_hours_are_announced(self, world):
        """A 429 with a long Retry-After makes one poll cycle last over an hour."""
        world.add("service")
        world.add("service")

        def cloud(t, prompt):
            world.clock.now += 2400
            return _status(429, {"error": "x"})

        world.cloud = cloud
        await world.run(2 * DAY)
        assert world.titles == [HELD]

    async def test_labeling_alone_failing_is_announced(self, world):
        """The sender check going through is not service mail going through."""
        world.add("service")
        world.add("service")
        world.cloud = lambda t, prompt: (
            _healthy_cloud(t, prompt) if "Classify the sender" in prompt
            else _status(503, {"error": "x"})
        )
        await world.run(5 * HOUR)
        assert world.titles == [HELD]

    async def test_a_fault_that_moves_from_the_sender_check_to_labeling_is_one_fault(self, world):
        """Same provider, no mail labeled in between: nothing has cleared."""
        world.arrivals = lambda t: ["service"] if t % HOUR == 0 else []
        world.cloud = lambda t, prompt: (
            _healthy_cloud(t, prompt)
            if t > 5 * HOUR and "Classify the sender" in prompt
            else _status(503, {"error": "x"})
        )
        await world.run(12 * HOUR)
        assert world.labeled == []
        assert world.titles == [HELD]


class TestTheSleepingLaptop:
    """The local model is on a laptop that sleeps: that is routine (issue #24)."""

    @pytest.mark.parametrize(
        "asleep",
        [httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"),
         httpx.ReadTimeout("went to sleep mid-answer"), httpx.ReadError("dropped")],
    )
    async def test_nights_offline_push_nothing(self, world, asleep):
        def local(t, prompt):
            if (t % DAY) > 10 * HOUR:
                raise asleep
            return _answer("FYI")

        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.local = local
        await world.run(5 * DAY)
        assert world.pushes == []

    async def test_an_awake_model_that_refuses_everything_is_announced_once(self, world):
        """An answer from the laptop is not a sleeping laptop: 404 by day (the model
        is not loaded), asleep by night, service mail fine throughout."""
        def local(t, prompt):
            if (t % DAY) > 10 * HOUR:
                raise httpx.ConnectError("asleep")
            return _status(404, {"error": "model not found"})

        world.step = LONG_STEP
        world.arrivals = lambda t: ["person", "service"] if t % HOUR == 0 else []
        world.local = local
        await world.run(4 * DAY)
        assert world.titles == [HELD]
        assert "local model" in world.pushes[0][1]


class TestOtherSharedCauses:
    async def test_an_unreachable_proxy_is_announced_once_and_cleared(self, world):
        world.add("service")
        world.poll = lambda t: ProxyUnavailableError("down") if STEP < t < 10 * HOUR else None
        world.write = lambda t: ProxyUnavailableError("down") if t < 10 * HOUR else None
        await world.run(12 * HOUR)
        assert world.titles == [HELD, CLEARED]
        assert "Reading the inbox" in world.pushes[0][1]
        assert world.inbox == {}

    async def test_a_proxy_that_is_down_when_the_daemon_starts_is_announced(self, world):
        """The label check at startup waits for the proxy outside the poll loop."""
        world.add("service")
        world.poll = lambda t: ProxyUnavailableError("down") if t < 10 * HOUR else None
        await world.run(12 * HOUR)
        assert world.titles == [HELD, CLEARED]
        assert world.inbox == {}

    async def test_a_restart_into_a_proxy_outage_goes_on_counting(self, world):
        world.poll = lambda t: ProxyUnavailableError("down") if t >= STEP else None
        await world.run(2 * HOUR)
        await world.run(HOUR + 3 * STEP)
        assert world.titles == [HELD]

    async def test_a_refused_proxy_key_in_a_restart_loop_is_announced_once(self, world):
        """The daemon exits at startup on this one, so no process lives for long."""
        world.poll = lambda t: ProxyAuthError("refused")
        for _restart in range(40):
            with pytest.raises(ProxyAuthError):
                await world.run(DAY)
            world.clock.now += STEP
        assert world.titles == [HELD]

    async def test_passing_the_label_check_does_not_clear_a_failing_poll(self, world):
        """Labels can be listed while the poll itself is rejected: only a poll
        answers for the poll, or each restart would start the count again."""
        world.poll = lambda t: ProxyError("bad query")
        world.verify = lambda t: None
        for _restart in range(4):
            await world.run(HOUR)
        assert world.titles == [HELD]

    async def test_failing_label_writes_are_announced(self, world):
        world.add("service")
        world.add("person")
        world.write = lambda t: ProxyUnavailableError("write path down")
        await world.run(4 * HOUR)
        assert world.titles == [HELD]
        assert "Writing labels" in world.pushes[0][1]

    async def test_a_rejected_write_is_a_human_answer_not_a_fault(self, world):
        """D6: a proxy 403 on a write says "not now"."""
        world.add("service")
        world.add("person")
        world.write = lambda t: ProxyForbiddenError("rejected")
        await world.run(12 * HOUR)
        assert world.pushes == []

    async def test_an_unwritable_assessments_file_is_announced(self, world):
        world.add("newsletter")
        (world.tmp_path / "assessments.jsonl").mkdir()
        await world.run(4 * HOUR)
        assert world.titles == [HELD]
        assert "assessments file" in world.pushes[0][1]

    async def test_a_newsletter_hold_does_not_stop_email_triage(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.grader = lambda t, prompt: _status(503, {"error": "x"})
        await world.run(2 * DAY)
        assert world.titles == [HELD]
        assert "Newsletter grading" in world.pushes[0][1]
        assert world.waiting == {"newsletter"}

    @pytest.mark.parametrize("status, titles", [(429, []), (503, []), (404, [HELD])])
    async def test_what_the_local_address_answers_decides_whether_it_counts(
        self, world, status, titles
    ):
        """429 and 5xx are what a gateway in front of a sleeping laptop says."""
        world.add("person")
        world.add("person")
        world.local = lambda t, prompt: _status(status, {"error": "x"})
        await world.run(8 * HOUR)
        assert world.titles == titles

    async def test_a_refusal_from_the_local_address_does_not_stop_service_mail(self, world):
        """VIP mail makes no cloud call, so nothing would restart the halt count."""
        world.add("vip")
        world.add("vip")
        world.local = lambda t, prompt: _status(401, AUTH_BODY)
        world.arrivals = lambda t: ["service"] if t >= HOUR else []
        await world.run(5 * HOUR)
        assert world.waiting == {"vip"}
        assert world.labeled.count("service") >= 20
        assert world.titles == [HELD]
        assert "local model" in world.pushes[0][1]

    async def test_a_refused_local_key_behind_a_working_cloud_is_announced(self, world):
        """A local refusal does not halt; the held-backlog clock reports it."""
        world.add("person")
        world.add("person")
        world.local = lambda t, prompt: _status(401, AUTH_BODY)
        await world.run(4 * HOUR)
        assert world.titles == [HELD]
        assert world.labeled == []


class TestNothingPrivateIsPushed:
    async def test_no_subject_sender_id_key_or_provider_body(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.cloud = lambda t, prompt: _status(404, {"error": "PROVIDER-BODY SECRET-SUBJECT"})
        world.grader = lambda t, prompt: _status(401, {"error": "PROVIDER-BODY SECRET-KEY"})
        world.write = lambda t: RuntimeError("SECRET-SUBJECT person@example.com")
        await world.run(DAY)
        assert len(world.pushes) >= 3
        text = "\n".join(part for push in world.pushes for part in push)
        for secret in ("SECRET", "PROVIDER-BODY", "thread-9", "@example.com", RECIPIENT):
            assert secret not in text


class TestRestarts:
    async def test_a_restart_loop_does_not_repeat_either_push(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        world.grader = lambda t, prompt: _status(401, AUTH_BODY)
        for _restart in range(20):
            await world.run(4 * LONG_STEP)
        assert sorted(world.titles) == ["email-labeler halted: newsletter grading", HELD]

    async def test_vip_mail_answered_after_a_restart_does_not_repeat_the_halt_push(self, world):
        """The local model answering says nothing about the cloud key."""
        world.add("service")
        world.cloud = lambda t, prompt: _status(401, AUTH_BODY)
        await world.run(HOUR)
        for _restart in range(5):
            world.add("vip")
            await world.run(HOUR)
        assert world.titles == ["email-labeler halted: email triage"]
        assert world.labeled == ["vip"] * 5

    async def test_a_newsletter_key_refused_again_after_an_answer_is_announced_again(self, world):
        """Announced before the restart, answered since: the next refusal is news."""
        refused = lambda t, prompt: _status(401, AUTH_BODY)  # noqa: E731
        world.add("newsletter")
        world.grader = refused
        await world.run(HOUR)
        world.grader = lambda t, prompt: _answer("NO_STORIES")
        await world.run(HOUR)
        world.add("newsletter")
        world.grader = refused
        await world.run(HOUR)
        assert world.titles == ["email-labeler halted: newsletter grading"] * 2

    async def test_the_clock_goes_on_across_a_restart(self, world):
        world.add("service")
        world.add("service")
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        await world.run(2 * HOUR)
        await world.run(HOUR + STEP)
        assert world.titles == [HELD]

    async def test_a_new_container_starts_afresh(self, world):
        """Recreating the container removes the file: a wrong new key is news."""
        world.arrivals = lambda t: ["service"]
        world.cloud = lambda t, prompt: _status(401, AUTH_BODY)
        await world.run(DAY)
        (world.tmp_path / "notify-state.json").unlink()
        await world.run(DAY)
        assert world.titles == ["email-labeler halted: email triage"] * 2

    async def test_a_key_that_was_accepted_in_between_is_a_new_event(self, world):
        healthy, refused = world.cloud, lambda t, prompt: _status(401, AUTH_BODY)
        world.arrivals = lambda t: ["service"]
        world.cloud = refused
        await world.run(HOUR)
        world.cloud = healthy
        await world.run(HOUR)
        world.cloud = refused
        await world.run(HOUR)
        assert world.titles == ["email-labeler halted: email triage"] * 2

    @pytest.mark.parametrize("content", [
        "", "{", "[]", '{"version": 1}', '{"holds": 3}', '{"halts": {"email triage": 3}, "holds": {}}',
        "[" * 100_000,
        '{"halts": {}, "holds": {"poll": {"threads": {"poll": 0}, "last_held_at": null, '
        '"announced_from": null, "accrued": 1' + "0" * 400 + "}}}",
    ], ids=range(8))
    async def test_an_unreadable_state_file_is_ignored_with_a_warning(self, world, caplog, content):
        (world.tmp_path / "notify-state.json").write_text(content)
        world.add("service")
        with caplog.at_level(logging.WARNING, logger="email-labeler"):
            await world.run(2 * STEP)
        assert world.inbox == {}
        assert sum("notify state" in r.getMessage() for r in caplog.records) == 1

    async def test_an_unwritable_state_file_costs_only_the_memory(self, world, caplog):
        world.overrides = {"notify_state_file": str(world.tmp_path / "missing" / "x.json")}
        world.arrivals = lambda t: ["service"] if t < HOUR else []
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        with caplog.at_level(logging.WARNING, logger="email-labeler"):
            await world.run(5 * HOUR)
        assert world.titles == [HELD]
        assert sum("notify state" in r.getMessage() for r in caplog.records) == 1

    async def test_the_file_holds_no_mail_content(self, world):
        world.arrivals, world.step = week_of_mail, LONG_STEP
        world.cloud = lambda t, prompt: _status(404, {"error": "SECRET-BODY"})
        await world.run(4 * HOUR)
        text = (world.tmp_path / "notify-state.json").read_text()
        assert json.loads(text)["holds"]["cloud"]["announced_from"] is not None
        assert "SECRET" not in text
        assert "@" not in text


class TestDelivery:
    async def test_a_push_that_does_not_land_is_tried_again_hourly(self, world):
        world.add("service")
        world.add("service")
        world.cloud = lambda t, prompt: _status(503, {"error": "x"})
        world.ntfy_up = False
        await world.run(5 * HOUR)
        assert world.titles == []
        world.ntfy_up = True
        await world.run(HOUR + 2 * STEP)
        assert world.titles == [HELD]


class TestConfig:
    def test_shipped_values(self):
        config = load_config()["daemon"]
        assert config["held_backlog_push_seconds"] == 3 * HOUR
        assert config["notify_state_file"].startswith("/tmp/")

    def test_every_daemon_key_is_in_the_operator_reference(self):
        reference = (Path(daemon.__file__).parent / "README-technical.md").read_text()
        section = reference.split("### Daemon settings")[1].split("\n### ")[0]
        assert [k for k in load_config()["daemon"] if f"`{k}`" not in section] == []

    @pytest.mark.parametrize("bad", ["10800", 0, 1.5])
    async def test_a_bad_threshold_stops_the_daemon_at_startup(self, world, bad, caplog):
        world.overrides = {"held_backlog_push_seconds": bad}
        with pytest.raises(SystemExit):
            await world.run(STEP)
        assert any("held_backlog_push_seconds" in r.getMessage() for r in caplog.records)
