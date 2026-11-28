"""Unit tests for timeline synchronization, easing curve, and dirty frame tracking."""

from pathlib import Path
import unittest

from src.schemas import AnnotationStep
from src.timeline_sync import TimelineSynchronizer, ease_in_out
from src.video_renderer import get_ffmpeg_binary


class TestTimelineSync(unittest.TestCase):
    """Test suite for timeline calculations and FFmpeg binary discovery."""

    def test_ease_in_out_bounds_and_symmetry(self) -> None:
        # Endpoints
        self.assertEqual(ease_in_out(0.0), 0.0)
        self.assertEqual(ease_in_out(0.5), 0.5)
        self.assertEqual(ease_in_out(1.0), 1.0)

        # Clamping
        self.assertEqual(ease_in_out(-1.0), 0.0)
        self.assertEqual(ease_in_out(2.0), 1.0)

        # Strict Monotonicity
        prev = 0.0
        for i in range(1, 101):
            val = ease_in_out(i / 100.0)
            self.assertGreaterEqual(val, prev)
            prev = val

    def test_timeline_synchronizer_frame_states(self) -> None:
        steps = [
            AnnotationStep(
                step_id=1,
                start_sec=1.0,
                end_sec=3.0,
                spoken_summary="First step",
                intent="equation",
                text_or_equation="v = u + at",
                norm_box=[100, 400, 500, 500],
            ),
            AnnotationStep(
                step_id=2,
                start_sec=4.0,
                end_sec=6.0,
                spoken_summary="Second step",
                intent="box",
                text_or_equation="v = 20 m/s",
                norm_box=[100, 520, 500, 620],
            ),
        ]

        audio_duration = 7.0
        fps = 10
        sync = TimelineSynchronizer(steps, audio_duration=audio_duration, fps=fps)

        # Total frames must equal ceil(7.0 * 10) = 70
        self.assertEqual(sync.total_frames, 70)

        # 1. Frame at t = 0.5s (before any step)
        # frame 5 -> t = 5/10 = 0.5s
        state_pre = sync.get_frame_state(5)
        self.assertIsNone(state_pre.active_step_id)
        self.assertEqual(state_pre.highest_completed_step_id, 0)

        # 2. Frame at t = 2.0s (midway through step 1: 1.0 to 3.0)
        # frame 20 -> t = 2.0s
        state_mid1 = sync.get_frame_state(20)
        self.assertEqual(state_mid1.active_step_id, 1)
        self.assertEqual(state_mid1.active_step_progress, 0.5)
        self.assertTrue(state_mid1.is_dirty)

        # 3. Frame at t = 3.5s (pause between step 1 and step 2)
        # frame 35 -> t = 3.5s
        state_pause1 = sync.get_frame_state(35)
        self.assertIsNone(state_pause1.active_step_id)
        self.assertEqual(state_pause1.highest_completed_step_id, 1)

        # Second consecutive frame in the same pause (frame 36 -> t = 3.6s)
        state_pause2 = sync.get_frame_state(36)
        # Buffer reuse optimization: is_dirty should be False!
        self.assertFalse(state_pause2.is_dirty)

        # 4. Frame at t = 5.0s (midway through step 2: 4.0 to 6.0)
        # frame 50 -> t = 5.0s
        state_mid2 = sync.get_frame_state(50)
        self.assertEqual(state_mid2.active_step_id, 2)
        self.assertEqual(state_mid2.active_step_progress, 0.5)
        self.assertTrue(state_mid2.is_dirty)

        # 5. Frame at t = 6.5s (after all steps completed)
        # frame 65 -> t = 6.5s
        state_post = sync.get_frame_state(65)
        self.assertIsNone(state_post.active_step_id)
        self.assertEqual(state_post.highest_completed_step_id, 2)

        # 6. Exact step_progress_map guarantees hidden before start_sec and visible after end_sec
        self.assertEqual(sync.get_step_progress_map(0.5), {1: 0.0, 2: 0.0})
        self.assertEqual(sync.get_step_progress_map(2.0), {1: 0.5, 2: 0.0})
        self.assertEqual(sync.get_step_progress_map(3.5), {1: 1.0, 2: 0.0})
        self.assertEqual(sync.get_step_progress_map(5.0), {1: 1.0, 2: 0.5})
        self.assertEqual(sync.get_step_progress_map(6.5), {1: 1.0, 2: 1.0})

    def test_underline_and_highlight_capped_under_one_second(self) -> None:
        steps = [
            AnnotationStep(
                step_id=1,
                start_sec=1.0,
                end_sec=12.0,  # Overly long raw duration
                spoken_summary="Underline given point",
                intent="underline",
                norm_box=[100, 100, 300, 140],
            ),
            AnnotationStep(
                step_id=2,
                start_sec=3.0,
                end_sec=10.0,
                spoken_summary="Highlight expression",
                intent="highlight",
                norm_box=[100, 200, 300, 240],
            ),
        ]
        sync = TimelineSynchronizer(steps, audio_duration=15.0, fps=30)
        self.assertLess(sync.steps[0].end_sec - sync.steps[0].start_sec, 1.0)
        self.assertLess(sync.steps[1].end_sec - sync.steps[1].start_sec, 1.0)

        # Before start: 0.0; during fast animation: > 0.0; after 0.8s: 1.0 (stays visible)
        self.assertEqual(sync.get_step_progress_map(0.9)[1], 0.0)
        self.assertGreater(sync.get_step_progress_map(1.3)[1], 0.0)
        self.assertEqual(sync.get_step_progress_map(1.8)[1], 1.0)
        self.assertEqual(sync.get_step_progress_map(14.0)[1], 1.0)

    def test_ffmpeg_binary_available(self) -> None:
        binary = get_ffmpeg_binary()
        self.assertTrue(Path(binary).is_file())


if __name__ == "__main__":
    unittest.main()
