# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OpenEnv traffic-signal environment backed by a deterministic queue simulator."""

from __future__ import annotations

from random import Random
from typing import Any, Dict, List, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

try:
    from ..models import SmartTrafficAction, SmartTrafficObservation, SmartTrafficState
    from ..simulator import (
        AXIS_TO_LANES,
        SCENARIOS,
        build_intersection_ids,
        choose_override_axis,
        downstream_index,
        inbound_rate,
        network_pressure,
        phase_one_hot,
        sample_arrivals,
        score_from_metrics,
    )
except ImportError:
    from models import SmartTrafficAction, SmartTrafficObservation, SmartTrafficState
    from simulator import (
        AXIS_TO_LANES,
        SCENARIOS,
        build_intersection_ids,
        choose_override_axis,
        downstream_index,
        inbound_rate,
        network_pressure,
        phase_one_hot,
        sample_arrivals,
        score_from_metrics,
    )


class SmartTrafficEnvironment(Environment):
    """Queue-based smart-city traffic environment with emergency priority."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        super().__init__()
        self._scenario = SCENARIOS["task_easy"]
        self._rng = Random(0)
        self._seed = 0
        self._intersection_ids = build_intersection_ids(
            self._scenario.rows, self._scenario.cols
        )
        self._phase_indices = [0 for _ in self._intersection_ids]
        self._active_axes = [0 for _ in self._intersection_ids]
        self._steps_since_change = [0 for _ in self._intersection_ids]
        self._regular_queues = [[0, 0, 0, 0] for _ in self._intersection_ids]
        self._emergency_queues = [[0, 0, 0, 0] for _ in self._intersection_ids]
        self._throughput = 0
        self._emergency_spawned = 0
        self._emergency_cleared = 0
        self._cumulative_wait = 0.0
        self._cumulative_emergency_wait = 0.0
        self._last_reward = 0.0
        self._current_step = 0
        self._state = SmartTrafficState(
            episode_id=str(uuid4()),
            step_count=0,
            scenario_id=self._scenario.scenario_id,
            seed=self._seed,
            max_steps=self._scenario.max_steps,
            grid_rows=self._scenario.rows,
            grid_cols=self._scenario.cols,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        scenario_id: str = "task_easy",
        **_: Any,
    ) -> SmartTrafficObservation:
        if scenario_id not in SCENARIOS:
            raise ValueError(f"Unknown scenario_id '{scenario_id}'")
        self._scenario = SCENARIOS[scenario_id]
        self._seed = int(seed if seed is not None else 7)
        self._rng = Random(self._seed)
        self._intersection_ids = build_intersection_ids(
            self._scenario.rows, self._scenario.cols
        )
        self._phase_indices = [0 for _ in self._intersection_ids]
        self._active_axes = [0 for _ in self._intersection_ids]
        self._steps_since_change = [
            self._scenario.min_green_steps for _ in self._intersection_ids
        ]
        self._regular_queues = [[0, 0, 0, 0] for _ in self._intersection_ids]
        self._emergency_queues = [[0, 0, 0, 0] for _ in self._intersection_ids]
        self._throughput = 0
        self._emergency_spawned = 0
        self._emergency_cleared = 0
        self._cumulative_wait = 0.0
        self._cumulative_emergency_wait = 0.0
        self._last_reward = 0.0
        self._current_step = 0
        self._state = SmartTrafficState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            scenario_id=self._scenario.scenario_id,
            seed=self._seed,
            max_steps=self._scenario.max_steps,
            grid_rows=self._scenario.rows,
            grid_cols=self._scenario.cols,
            intersection_ids=self._intersection_ids,
            current_phase_indices=self._phase_indices[:],
            served_axis_indices=self._active_axes[:],
            steps_since_change=self._steps_since_change[:],
            queue_lengths=[row[:] for row in self._regular_queues],
            emergency_queue_lengths=[row[:] for row in self._emergency_queues],
            metrics=self._metrics(),
        )
        self._inject_external_arrivals()
        return self._build_observation(reward=0.0, done=False)

    def step(
        self,
        action: SmartTrafficAction,
        timeout_s: Optional[float] = None,
        **_: Any,
    ) -> SmartTrafficObservation:
        del timeout_s
        if len(action.phase_indices) != len(self._intersection_ids):
            raise ValueError(
                f"Expected {len(self._intersection_ids)} phase choices, got {len(action.phase_indices)}"
            )

        prev_total_queue = self._total_regular_queue() + 4 * self._total_emergency_queue()
        prev_throughput = self._throughput
        prev_emergency_cleared = self._emergency_cleared
        transferred_regular = [[0, 0, 0, 0] for _ in self._intersection_ids]
        transferred_emergency = [[0, 0, 0, 0] for _ in self._intersection_ids]
        served_axes: List[int] = []

        for idx, command in enumerate(action.phase_indices):
            emergency_present = sum(self._emergency_queues[idx]) > 0
            if command == 2:
                served_axis = choose_override_axis(
                    self._emergency_queues[idx], self._regular_queues[idx]
                )
            else:
                served_axis = command

            can_switch = self._steps_since_change[idx] >= self._scenario.min_green_steps
            if command in (0, 1) and served_axis != self._active_axes[idx] and not can_switch:
                served_axis = self._active_axes[idx]
                command = served_axis

            switch_penalty = 0
            if served_axis != self._active_axes[idx]:
                switch_penalty = (
                    0 if command == 2 and emergency_present else self._scenario.switch_penalty
                )
                self._steps_since_change[idx] = 0
            else:
                self._steps_since_change[idx] += 1

            self._phase_indices[idx] = command
            self._active_axes[idx] = served_axis
            served_axes.append(served_axis)
            lane_capacity = max(0, self._scenario.lane_capacity - switch_penalty)
            self._serve_axis(
                idx,
                served_axis,
                lane_capacity,
                transferred_regular,
                transferred_emergency,
            )

        for idx in range(len(self._intersection_ids)):
            for lane in range(4):
                self._regular_queues[idx][lane] += transferred_regular[idx][lane]
                self._emergency_queues[idx][lane] += transferred_emergency[idx][lane]

        self._current_step += 1
        self._inject_external_arrivals()

        self._cumulative_wait += self._total_regular_queue()
        self._cumulative_emergency_wait += self._total_emergency_queue() * 2.5

        current_total_queue = self._total_regular_queue() + 4 * self._total_emergency_queue()
        queue_improvement = prev_total_queue - current_total_queue
        reward = (
            0.08 * queue_improvement
            + 0.08 * (self._throughput - prev_throughput)
            + 0.6 * (self._emergency_cleared - prev_emergency_cleared)
            - 0.03 * self._total_regular_queue()
            - 0.16 * self._total_emergency_queue()
        )
        self._last_reward = round(reward, 4)
        done = self._current_step >= self._scenario.max_steps

        observation = self._build_observation(reward=self._last_reward, done=done)
        observation.metadata["served_axis_indices"] = served_axes
        observation.metadata["phase_commands"] = action.phase_indices
        return observation

    @property
    def state(self) -> SmartTrafficState:
        return self._state

    def _serve_axis(
        self,
        intersection_index: int,
        axis_index: int,
        lane_capacity: int,
        transferred_regular: List[List[int]],
        transferred_emergency: List[List[int]],
    ) -> None:
        for lane_index in AXIS_TO_LANES[axis_index]:
            emergency_to_move = min(
                lane_capacity, self._emergency_queues[intersection_index][lane_index]
            )
            self._emergency_queues[intersection_index][lane_index] -= emergency_to_move
            regular_capacity = max(0, lane_capacity - emergency_to_move)
            regular_to_move = min(
                regular_capacity, self._regular_queues[intersection_index][lane_index]
            )
            self._regular_queues[intersection_index][lane_index] -= regular_to_move
            self._route_departures(
                intersection_index,
                lane_index,
                regular_to_move,
                emergency_to_move,
                transferred_regular,
                transferred_emergency,
            )

    def _route_departures(
        self,
        intersection_index: int,
        lane_index: int,
        regular_count: int,
        emergency_count: int,
        transferred_regular: List[List[int]],
        transferred_emergency: List[List[int]],
    ) -> None:
        downstream = downstream_index(
            intersection_index,
            lane_index,
            self._scenario.rows,
            self._scenario.cols,
        )
        if emergency_count:
            if downstream is None:
                self._throughput += emergency_count
                self._emergency_cleared += emergency_count
            else:
                transferred_emergency[downstream][lane_index] += emergency_count

        for _ in range(regular_count):
            if downstream is not None and self._rng.random() < 0.58:
                transferred_regular[downstream][lane_index] += 1
            else:
                self._throughput += 1

    def _inject_external_arrivals(self) -> None:
        step_for_arrivals = self._current_step
        for idx in range(len(self._intersection_ids)):
            for lane in range(4):
                if (
                    downstream_index(idx, lane, self._scenario.rows, self._scenario.cols)
                    is None
                ):
                    arrivals = sample_arrivals(
                        inbound_rate(self._scenario, idx, lane, step_for_arrivals),
                        self._rng,
                    )
                    self._regular_queues[idx][lane] += arrivals

        if step_for_arrivals in self._scenario.emergency_schedule:
            boundary_options = []
            for idx in range(len(self._intersection_ids)):
                for lane in range(4):
                    if (
                        downstream_index(
                            idx, lane, self._scenario.rows, self._scenario.cols
                        )
                        is None
                    ):
                        boundary_options.append((idx, lane))
            emergency_idx, emergency_lane = boundary_options[
                step_for_arrivals % len(boundary_options)
            ]
            self._emergency_queues[emergency_idx][emergency_lane] += 1
            self._emergency_spawned += 1

    def _build_observation(
        self, reward: float, done: bool
    ) -> SmartTrafficObservation:
        metrics = self._metrics()
        inbound = [
            [
                round(inbound_rate(self._scenario, idx, lane, self._current_step), 3)
                for lane in range(4)
            ]
            for idx in range(len(self._intersection_ids))
        ]
        observation = SmartTrafficObservation(
            scenario_id=self._scenario.scenario_id,
            step_index=self._current_step,
            max_steps=self._scenario.max_steps,
            grid_rows=self._scenario.rows,
            grid_cols=self._scenario.cols,
            intersection_ids=self._intersection_ids,
            current_phase_indices=self._phase_indices[:],
            served_axis_indices=self._active_axes[:],
            phase_one_hot=[phase_one_hot(phase) for phase in self._phase_indices],
            min_green_satisfied=[
                steps >= self._scenario.min_green_steps
                for steps in self._steps_since_change
            ],
            queue_lengths=[row[:] for row in self._regular_queues],
            emergency_queue_lengths=[row[:] for row in self._emergency_queues],
            inbound_demand=inbound,
            total_queue_length=self._total_regular_queue(),
            total_emergency_queue=self._total_emergency_queue(),
            cumulative_wait=round(self._cumulative_wait, 3),
            cumulative_emergency_wait=round(self._cumulative_emergency_wait, 3),
            throughput=self._throughput,
            emergency_vehicles_spawned=self._emergency_spawned,
            emergency_vehicles_cleared=self._emergency_cleared,
            network_pressure=round(
                network_pressure(self._regular_queues, self._emergency_queues), 3
            ),
            score_hint=score_from_metrics(self._scenario, metrics),
            reward=reward,
            done=done,
            metadata={
                "scenario_name": self._scenario.name,
                "lane_names": ["north", "east", "south", "west"],
                "metrics": metrics,
            },
        )
        self._state = SmartTrafficState(
            episode_id=self._state.episode_id,
            step_count=self._current_step,
            scenario_id=self._scenario.scenario_id,
            seed=self._seed,
            max_steps=self._scenario.max_steps,
            grid_rows=self._scenario.rows,
            grid_cols=self._scenario.cols,
            intersection_ids=self._intersection_ids[:],
            current_phase_indices=self._phase_indices[:],
            served_axis_indices=self._active_axes[:],
            steps_since_change=self._steps_since_change[:],
            queue_lengths=[row[:] for row in self._regular_queues],
            emergency_queue_lengths=[row[:] for row in self._emergency_queues],
            throughput=self._throughput,
            emergency_vehicles_spawned=self._emergency_spawned,
            emergency_vehicles_cleared=self._emergency_cleared,
            cumulative_wait=round(self._cumulative_wait, 3),
            cumulative_emergency_wait=round(self._cumulative_emergency_wait, 3),
            last_reward=reward,
            metrics=metrics,
        )
        return observation

    def _metrics(self) -> Dict[str, float]:
        elapsed = max(1, self._current_step or 1)
        return {
            "average_queue": round(self._cumulative_wait / elapsed, 4),
            "average_emergency_wait": round(
                self._cumulative_emergency_wait / max(1, self._emergency_spawned or 1),
                4,
            ),
            "throughput": float(self._throughput),
            "emergency_vehicles_spawned": float(self._emergency_spawned),
            "emergency_vehicles_cleared": float(self._emergency_cleared),
            "score": score_from_metrics(
                self._scenario,
                {
                    "average_queue": self._cumulative_wait / elapsed,
                    "average_emergency_wait": self._cumulative_emergency_wait
                    / max(1, self._emergency_spawned or 1),
                    "throughput": float(self._throughput),
                    "emergency_vehicles_spawned": float(self._emergency_spawned),
                    "emergency_vehicles_cleared": float(self._emergency_cleared),
                },
            ),
        }

    def _total_regular_queue(self) -> int:
        return sum(sum(row) for row in self._regular_queues)

    def _total_emergency_queue(self) -> int:
        return sum(sum(row) for row in self._emergency_queues)
