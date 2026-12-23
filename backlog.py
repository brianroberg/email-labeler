"""How long a shared cause has held mail back (decision D24, issue #94). Pure: no I/O.

D5 keeps a backlog whose failures have a shared cause: no strikes, no labels,
retry every cycle. That protects the mail and says nothing to the operator, so
from 2026-12-16 to 2026-12-22 a refused key held most of the inbox unnoticed.
The daemon had no quiet cycle and no fully failing one to notice: VIP mail
(which skips the sender check) and newsletters (another provider) went through.

So the question "is it still broken?" is asked per ROUTE, a step that mail has to
get through, and only mail getting through that same step answers it. Each route
has its own clock:

* The clock runs from cycle to cycle while something fails on the route.
* When nothing passed the route, everything held so far stays held, including
  threads no longer on the page: a newer page or Brian's own filing is no sign
  that the cause has gone.
* When something did pass and nothing failed, the hold is over. When some passed
  and others failed, those that passed leave and the rest stay held, each from
  the time it was first held: a provider that answers one request in a hundred
  still holds the inbox. One thread failing alone beside an answered one is that
  thread's problem (D5's masquerade), not a shared cause, and counts as nothing.
* A cycle in which the route was not tried says nothing, and does not count as
  held time.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

# Longest idle time between two failing cycles that still counts as held. Above the
# poll loop's longest backoff (10 x poll_interval); a longer one is a daemon that
# was stopped, about which nothing is known. The time a cycle takes is not idle.
MAX_GAP_SECONDS = 3600.0

EMAIL = "email triage"
NEWSLETTER = "newsletter grading"


@dataclass(frozen=True)
class Route:
    """``label``: the step, in the push. ``function``: whose halt covers it (None:
    both use it). ``min_threads``: how many held threads make the cause shared."""

    label: str
    function: str | None = None
    min_threads: int = 2


POLL, FETCH, CLOUD, PERSON_LABEL, GRADING, SINK, LABEL_WRITE = (
    "poll", "fetch", "cloud", "person_label", "grading", "sink", "label_write",
)

ROUTES: dict[str, Route] = {
    # One failed poll holds the whole inbox, and an unwritable file holds every
    # newsletter. Newsletters are few: waiting for a second could take days.
    POLL: Route("Reading the inbox through the api-proxy", min_threads=1),
    FETCH: Route("Fetching mail threads through the api-proxy"),
    # One provider, so one fault: a thread is through when its last cloud request
    # is answered (the sender check for personal mail, the labeling for service mail).
    CLOUD: Route("Email triage: the cloud model (sender check, labeling of service mail)", EMAIL),
    PERSON_LABEL: Route("Email triage: the local model's labeling of personal mail", EMAIL),
    GRADING: Route("Newsletter grading: the model's answers", NEWSLETTER, min_threads=1),
    SINK: Route("Newsletter grading: writing the assessments file", NEWSLETTER, min_threads=1),
    LABEL_WRITE: Route("Writing labels through the api-proxy"),
}


@dataclass
class CycleEvidence:
    """What one poll cycle showed: per route the threads that got through it, and
    the threads a non-thread-specific failure stopped there, with the error type.

    Only the type's name is kept. An error's text can carry the provider's body,
    and through it the mail."""

    passing: dict[str, set[str]] = field(default_factory=dict)
    failing: dict[str, dict[str, str]] = field(default_factory=dict)

    def passed(self, route: str, thread_id: str) -> None:
        self.passing.setdefault(route, set()).add(thread_id)

    def hold(self, route: str, thread_id: str, exc: BaseException) -> None:
        self.failing.setdefault(route, {})[thread_id] = type(exc).__name__

    def release(self, thread_ids: Iterable[str]) -> None:
        """Drop threads the cycle attribution blamed: not a shared cause (D5)."""
        blamed = set(thread_ids)
        for threads in self.failing.values():
            for tid in blamed & threads.keys():
                del threads[tid]


@dataclass
class _Clock:
    # Seconds of held time so far, and for each held thread its value when the
    # thread was first held: the thread's age is the difference.
    accrued: float = 0.0
    threads: dict[str, float] = field(default_factory=dict)
    # Wall time of the previous cycle if the route was failing in it, else None.
    last_held_at: float | None = None
    # ``accrued`` at the start of the hold that was announced; None: not announced.
    announced_from: float | None = None
    last_attempt_at: float | None = None
    causes: list[str] = field(default_factory=list)
    failing_now: int = 0

    @property
    def held_for(self) -> float:
        return self.accrued - min(self.threads.values()) if self.threads else 0.0


class BacklogHolds:
    """One clock per route. ``now`` is wall time, so that it survives a restart."""

    def __init__(self) -> None:
        self._clocks: dict[str, _Clock] = {}

    def observe(
        self, evidence: CycleEvidence, now: float, busy: float = 0.0
    ) -> list[tuple[str, float]]:
        """Take in one cycle that ended ``now`` and took ``busy`` seconds.
        Returns (route, seconds held) for each ANNOUNCED hold that it ended."""
        cleared = []
        for route in ROUTES:
            failing = evidence.failing.get(route, {})
            passed = evidence.passing.get(route, set())
            clock = self._clocks.get(route)
            if passed and len(failing) == 1:
                # On a one-thread route this thread may be what was announced; it
                # is still stuck, so that hold is neither over nor a new one.
                announced = clock is not None and clock.announced_from is not None
                if not (announced and ROUTES[route].min_threads == 1
                        and failing.keys() <= clock.threads.keys()):
                    failing = {}
            if clock is None:
                if not failing:
                    continue
                clock = self._clocks[route] = _Clock()
            if passed:
                clock.threads = {
                    t: s for t, s in clock.threads.items() if failing and t not in passed
                }
            if failing:
                if clock.last_held_at is not None:
                    idle = now - clock.last_held_at - busy
                    clock.accrued += busy + (idle if 0.0 <= idle <= MAX_GAP_SECONDS else 0.0)
                clock.causes = sorted(set(failing.values()))
                for tid in failing:
                    clock.threads.setdefault(tid, clock.accrued)
            clock.last_held_at = now if failing else None
            clock.failing_now = len(failing)
            if not clock.threads:
                if clock.announced_from is not None:
                    cleared.append((route, clock.accrued - clock.announced_from))
                del self._clocks[route]
        return cleared

    def due(self, threshold: float, retry_interval: float, now: float) -> list[str]:
        """Routes whose hold has reached ``threshold`` seconds and is not announced
        yet; after a push that did not land, again once per ``retry_interval``."""
        return [
            route
            for route, clock in self._clocks.items()
            if clock.announced_from is None
            and clock.failing_now
            and len(clock.threads) >= ROUTES[route].min_threads
            and clock.held_for >= threshold
            and (clock.last_attempt_at is None or now - clock.last_attempt_at >= retry_interval)
        ]

    def attempted(self, route: str, now: float, *, landed: bool) -> None:
        clock = self._clocks[route]
        clock.last_attempt_at = now
        if landed:
            clock.announced_from = min(clock.threads.values())

    def held_for(self, route: str) -> float:
        return self._clocks[route].held_for

    def causes(self, route: str) -> list[str]:
        return self._clocks[route].causes

    def failing_now(self, route: str) -> int:
        return self._clocks[route].failing_now

    def forget(self, function: str) -> None:
        """Drop the clocks of a halted function: its halt push reports the stop."""
        for route in [r for r in self._clocks if ROUTES[r].function == function]:
            del self._clocks[route]

    def to_state(self) -> dict:
        """JSON-ready state: what a restarted daemon needs to go on counting and
        not to announce twice."""
        return {
            route: {
                "accrued": clock.accrued,
                "threads": dict(clock.threads),
                "last_held_at": clock.last_held_at,
                "announced_from": clock.announced_from,
            }
            for route, clock in self._clocks.items()
        }

    @classmethod
    def from_state(cls, state: object) -> "BacklogHolds":
        """Inverse of ``to_state``. Raises ValueError on anything else."""

        def number(value: object, *, optional: bool = False) -> float | None:
            if value is None and optional:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"not a number: {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError("not a finite number")
            return float(value)

        holds = cls()
        if not isinstance(state, dict):
            raise ValueError("holds: not an object")
        for route, entry in state.items():
            if route not in ROUTES or not isinstance(entry, dict):
                raise ValueError("holds: unknown route or malformed entry")
            threads = entry.get("threads")
            if not isinstance(threads, dict) or not threads:
                raise ValueError("holds: no threads")
            holds._clocks[route] = _Clock(
                accrued=number(entry.get("accrued")),
                threads={tid: number(start) for tid, start in threads.items()},
                last_held_at=number(entry.get("last_held_at"), optional=True),
                announced_from=number(entry.get("announced_from"), optional=True),
            )
        return holds
