from vision_studio.detectors import Detection, HandObservation
from vision_studio.trackers import CentroidTracker, HandTrailTracker


def test_centroid_tracker_reset_clears_object_trails_and_ids() -> None:
    tracker = CentroidTracker()

    first = tracker.update([Detection((0, 0, 10, 10), "person", 0.9)])[0]
    tracker.reset()
    second = tracker.update([Detection((100, 100, 110, 110), "person", 0.9)])[0]

    assert first.track_id == 1
    assert second.track_id == 1
    assert second.trail == ((105, 105),)


def test_hand_trail_tracker_reset_clears_fingertip_trails() -> None:
    tracker = HandTrailTracker()
    hand = HandObservation("Right", 0.9, tuple((index, index) for index in range(9)))
    moved_hand = HandObservation("Right", 0.9, tuple((index + 20, index + 20) for index in range(9)))

    first = tracker.update([hand])[0]
    tracker.reset()
    second = tracker.update([moved_hand])[0]

    assert first.trail == ((8, 8),)
    assert second.trail == ((28, 28),)
