"""Timeline Synchronization and Frame State Management Module.

Maps discrete ExplanationSteps and continuous frame timestamps across the audio duration.
Computes smooth organic handwriting progress using an ease-in-out curve and tracks
dirty-frame status to reuse static frames during narration pauses.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

from src.schemas import AnnotationStep


def ease_in_out(t: float) -> float:
    """Smooth Hermite easing curve (smoothstep) for natural pen acceleration and finish.

    Guarantees:
    - ease_in_out(0.0) == 0.0
    - ease_in_out(0.5) == 0.5
    - ease_in_out(1.0) == 1.0
    - Smooth zero derivatives at endpoints, preventing robotic linear velocity.
    """
    clamped = max(0.0, min(1.0, float(t)))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def ease_out_fast(t: float) -> float:
    """Crisp ease-out curve (1 - (1 - t)^2.2) for sub-second underlines and highlights."""
    clamped = max(0.0, min(1.0, float(t)))
    return 1.0 - ((1.0 - clamped) ** 2.2)


@dataclass(frozen=True)
class TimelineFrameState:
    """Snapshot of active visual state for a single video frame."""

    frame_index: int
    timestamp_sec: float
    active_step_id: Optional[int]
    active_step_progress: float
    highest_completed_step_id: int
    is_dirty: bool  # True if pixels changed relative to previous frame


class TimelineSynchronizer:
    """Calculates frame-by-frame annotation states aligned with narration audio."""

    def __init__(
        self,
        steps: List[AnnotationStep],
        audio_duration: float,
        fps: int = 30,
        post_speech_delay_sec: float = 0.0,
    ):
        """Initialize timeline synchronizer.

        Args:
            steps: Chronologically sorted AnnotationStep instances.
            audio_duration: Narration audio length in seconds.
            fps: Video frames per second (typically 24 or 30).
            post_speech_delay_sec: Optional extra post-speech delay in seconds.
        """
        self.audio_duration = max(0.1, float(audio_duration))
        self.fps = max(1, int(fps))
        delay = max(0.0, float(post_speech_delay_sec))

        # Enforce sub-second pacing for underlines/highlights and brisk marks,
        # while letting equations/notes animate across their full spoken [start_sec, end_sec] window.
        normalized_steps: List[AnnotationStep] = []
        for s in sorted(steps, key=lambda st: st.start_sec):
            s_start = min(max(0.0, self.audio_duration - 0.25), s.start_sec + delay)
            s_end_raw = min(self.audio_duration, s.end_sec + delay)
            dur = max(0.2, s_end_raw - s_start)
            if s.intent in ("underline", "highlight"):
                capped_dur = max(0.30, min(0.75, dur))
                capped_end = min(self.audio_duration, round(s_start + capped_dur, 3))
            elif s.intent in ("arrow", "box", "checkmark"):
                capped_dur = max(0.40, min(2.00, dur))
                capped_end = min(self.audio_duration, round(s_start + capped_dur, 3))
            else:
                capped_end = min(self.audio_duration, round(s_end_raw, 3))

            if capped_end <= s_start:
                capped_end = min(self.audio_duration, round(s_start + 0.25, 3))
            normalized_steps.append(s.model_copy(update={"start_sec": round(s_start, 3), "end_sec": capped_end}))
        self.steps = normalized_steps

        # Total frames required to cover full audio timeline exactly
        self.total_frames = int(math.ceil(self.audio_duration * self.fps))

        # Cache of previous state for dirty frame evaluation
        self._last_evaluated_state: Optional[TimelineFrameState] = None

    def get_timestamp_for_frame(self, frame_index: int) -> float:
        """Return the elapsed time in seconds for a given 0-indexed frame."""
        return min(self.audio_duration, float(frame_index) / float(self.fps))

    def get_step_progress_map(self, timestamp_sec: float) -> Dict[int, float]:
        """Return exact reveal progress [0.0, 1.0] for every step at timestamp_sec.

        - Before `start_sec`: 0.0 (completely hidden)
        - During `[start_sec, end_sec)`: smooth ease_in_out progress
        - At or after `end_sec`: 1.0 (fully visible)
        """
        progress_map: Dict[int, float] = {}
        for step in self.steps:
            if timestamp_sec < step.start_sec:
                progress_map[step.step_id] = 0.0
            elif timestamp_sec >= step.end_sec:
                progress_map[step.step_id] = 1.0
            else:
                raw = (timestamp_sec - step.start_sec) / max(1e-4, step.end_sec - step.start_sec)
                if step.intent in ("underline", "highlight"):
                    progress_map[step.step_id] = round(ease_out_fast(raw), 4)
                else:
                    progress_map[step.step_id] = round(ease_in_out(raw), 4)
        return progress_map

    def get_frame_state(self, frame_index: int) -> TimelineFrameState:
        """Compute the visual state for a target frame index.

        Identifies whether a step is actively writing, what fraction of that step
        is revealed, which prior steps remain visible, and whether this frame is dirty
        (requiring a fresh canvas redraw) or clean (eligible for buffer reuse).
        """
        t = self.get_timestamp_for_frame(frame_index)

        # 1. Identify which step is actively writing at time t
        active_step: Optional[AnnotationStep] = None
        for step in self.steps:
            if step.start_sec <= t < step.end_sec:
                active_step = step
                break

        # 2. Identify highest completed step
        completed_steps = [s for s in self.steps if s.end_sec <= t]
        highest_completed_id = max([s.step_id for s in completed_steps], default=0)

        # 3. Calculate active progress and dirty status
        if active_step is not None:
            # Step is actively animating
            raw_progress = (t - active_step.start_sec) / max(1e-4, active_step.end_sec - active_step.start_sec)
            if active_step.intent in ("underline", "highlight"):
                eased_prog = ease_out_fast(raw_progress)
            else:
                eased_prog = ease_in_out(raw_progress)
            active_step_id = active_step.step_id
            is_dirty = True
        else:
            # No step is writing (teacher is speaking or pausing)
            active_step_id = None
            active_step_progress = 1.0

            # Frame is dirty ONLY if we just transitioned into this static state
            if self._last_evaluated_state is None:
                is_dirty = True
            elif self._last_evaluated_state.active_step_id is not None:
                # Active step just finished, so render final state once
                is_dirty = True
            elif self._last_evaluated_state.highest_completed_step_id != highest_completed_id:
                is_dirty = True
            else:
                # Still in the same pause: identical pixels!
                is_dirty = False

            eased_prog = 1.0

        state = TimelineFrameState(
            frame_index=frame_index,
            timestamp_sec=round(t, 4),
            active_step_id=active_step_id,
            active_step_progress=round(eased_prog, 4),
            highest_completed_step_id=highest_completed_id,
            is_dirty=is_dirty,
        )

        self._last_evaluated_state = state
        return state
