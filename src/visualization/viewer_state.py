"""Per-step bookkeeping the replay viewer keeps and the renderer draws.

Everything here is view state, not simulation state: it is owned by
``scripts/watch.py``, updated once per decision step, and handed to
``ApexMatrixEnv.render`` as ``env.render_overlays``. The environment reads it and
never writes it, so no overlay can perturb a trajectory.

The renderer duck-types this object rather than importing it, keeping the
dependency arrow ``visualization -> envs`` one-way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.envs.core_env import OVERLAY_ORDER
from src.envs.observation import STRIKE_COOLDOWN_STEPS

TRAIL_LENGTH = 30
# A flash spans a few frames so a strike is still readable when the viewer is
# stepping frame by frame or running at 4 fps.
FLASH_FRAMES = 3


class TrailBuffer:
    """Fixed-capacity ring of recent positions for the whole roster.

    Preallocated at construction and never grown: one ``(capacity, n, 2)``
    position array plus a matching validity mask. A dead agent stops recording,
    so its trail stops extending and then ages out instead of snapping to the
    origin -- the zeroed row a naive buffer would keep drawing.
    """

    def __init__(self, num_agents: int, capacity: int = TRAIL_LENGTH) -> None:
        """Allocate the ring.

        Args:
            num_agents: Roster size; rows are world rows.
            capacity: Number of past positions retained per agent.

        Raises:
            ValueError: ``capacity`` is not positive. A zero-length ring would
                silently disable the overlay rather than fail.
        """
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.num_agents = int(num_agents)
        self.capacity = int(capacity)
        self._positions = np.zeros(
            (self.capacity, self.num_agents, 2), dtype=np.float32
        )
        self._valid = np.zeros((self.capacity, self.num_agents), dtype=bool)
        self._next = 0
        self._filled = 0

    def __len__(self) -> int:
        """Return how many time slices have been recorded, up to ``capacity``."""
        return self._filled

    def clear(self) -> None:
        """Forget every recorded position, for an episode reset."""
        self._valid.fill(False)
        self._next = 0
        self._filled = 0

    def record(self, positions: NDArray[np.float32], alive: NDArray[np.bool_]) -> None:
        """Append one time slice.

        Args:
            positions: ``(n, 2)`` current positions, indexed by world row.
            alive: ``(n,)`` liveness mask; only living rows are marked valid.

        Raises:
            ValueError: ``positions`` does not match the allocated roster width.
        """
        if positions.shape != (self.num_agents, 2):
            raise ValueError(
                f"expected positions of shape {(self.num_agents, 2)}, "
                f"got {positions.shape}"
            )
        slot = self._next
        self._positions[slot] = positions
        self._valid[slot] = alive
        self._next = (slot + 1) % self.capacity
        self._filled = min(self._filled + 1, self.capacity)

    def trail(self, row: int) -> NDArray[np.float32]:
        """Return one agent's recorded positions, oldest first.

        Only slices in which the agent was alive are returned, so the result is
        shorter than ``capacity`` early in an episode and stops growing once the
        agent dies. Shape is ``(k, 2)``, possibly ``(0, 2)``.
        """
        if self._filled == 0:
            return np.zeros((0, 2), dtype=np.float32)
        order = (self._next - np.arange(self._filled, 0, -1)) % self.capacity
        keep = order[self._valid[order, row]]
        return self._positions[keep, row]


def detect_strikes(world: Any, infos: dict[str, dict[str, Any]]) -> dict[int, bool]:
    """Return ``{predator world row: hit}`` for strikes resolved this step.

    A strike attempt is identified by its cooldown, not by re-deriving the
    trigger condition: ``ApexMatrixEnv._resolve_strikes`` sets
    ``cooldown = STRIKE_COOLDOWN_STEPS`` the moment an attempt is accepted, and
    ``_advance_cooldowns`` has already decremented every cooldown earlier in the
    same step, so immediately after ``step`` the value equals
    ``STRIKE_COOLDOWN_STEPS`` on exactly the predators that just swung and on no
    others. Reading the commanded trigger channel instead would also count the
    predators that pulled it while still on cooldown, which fire nothing.

    ``damage_dealt`` in ``infos`` separates hit from miss, and **not** ``captures``.
    Since Milestone 3b a landed strike wounds rather than kills, so two of the three
    strikes that go into a lone kill produce no capture at all; reading captures
    would draw them as misses and report a hit rate a third of the truth. What is
    drawn is what the arena resolved: damage landed, or nothing did.

    Raises:
        KeyError: A predator that just swung has no entry in ``infos``. Reading a
            default of zero damage instead would classify it as a miss, so the
            one overlay that tells aiming from spraying would report a landed
            strike as a wasted one. Unreachable over 12 measured episodes, which
            is the reason to raise rather than tolerate it: if it ever does
            happen, the contract has changed and the drawing is wrong.
    """
    rows = np.flatnonzero(world.is_predator & (world.cooldown == STRIKE_COOLDOWN_STEPS))
    missing = [
        world.agent_ids[row] for row in rows if world.agent_ids[row] not in infos
    ]
    if missing:
        raise KeyError(
            f"strikes resolved for {missing} but infos carries no entry for them; "
            "hit and miss cannot be told apart"
        )
    return {
        int(row): float(infos[world.agent_ids[row]]["damage_dealt"]) > 0.0
        for row in rows
    }


@dataclass
class TriggerStats:
    """Per-predator trigger discipline, accumulated over an episode.

    Separates the two readings of a high capture count that the metric alone
    cannot: a predator that pulls the trigger on almost every live step is
    spraying and its captures are incidental, while one whose attempts mostly
    land is aiming.
    """

    live_steps: NDArray[np.int64]
    trigger_steps: NDArray[np.int64]
    attempts: NDArray[np.int64]
    hits: NDArray[np.int64]

    @classmethod
    def empty(cls, num_predators: int) -> TriggerStats:
        """Return zeroed counters for ``num_predators`` predators."""
        return cls(
            live_steps=np.zeros(num_predators, dtype=np.int64),
            trigger_steps=np.zeros(num_predators, dtype=np.int64),
            attempts=np.zeros(num_predators, dtype=np.int64),
            hits=np.zeros(num_predators, dtype=np.int64),
        )

    def reset(self) -> None:
        """Zero every counter, for an episode reset."""
        for counter in (self.live_steps, self.trigger_steps, self.attempts, self.hits):
            counter.fill(0)

    @property
    def duty_cycle(self) -> NDArray[np.float64]:
        """Return the fraction of live steps each predator held the trigger."""
        return self.trigger_steps / np.maximum(self.live_steps, 1)

    @property
    def hit_rate(self) -> NDArray[np.float64]:
        """Return each predator's landed fraction of resolved strike attempts."""
        return self.hits / np.maximum(self.attempts, 1)


@dataclass
class ViewerState:
    """Everything the renderer needs that the world state does not carry."""

    overlays: dict[str, bool] = field(
        default_factory=lambda: dict.fromkeys(OVERLAY_ORDER, True)
    )
    selected: str | None = None
    trails: TrailBuffer | None = None
    # World row -> (hit, frames of flash remaining).
    flashes: dict[int, tuple[bool, int]] = field(default_factory=dict)
    fps: float = 5.0
    paused: bool = False
    captures: int = 0
    grazes: int = 0
    evasions: int = 0
    selected_reward: float = 0.0
    policy_label: str = ""

    def toggle(self, name: str) -> None:
        """Flip one overlay. Unknown names are ignored, not created."""
        if name in self.overlays:
            self.overlays[name] = not self.overlays[name]

    def note_strikes(self, strikes: dict[int, bool]) -> None:
        """Start a flash for every strike resolved this step."""
        for row, hit in strikes.items():
            self.flashes[row] = (hit, FLASH_FRAMES)

    def age_flashes(self) -> None:
        """Expire flashes by one step, dropping those that have run out."""
        self.flashes = {
            row: (hit, remaining - 1)
            for row, (hit, remaining) in self.flashes.items()
            if remaining > 1
        }

    def reset_episode(self) -> None:
        """Clear per-episode counters, trails and flashes."""
        self.flashes.clear()
        self.captures = 0
        self.grazes = 0
        self.evasions = 0
        self.selected_reward = 0.0
        if self.trails is not None:
            self.trails.clear()
