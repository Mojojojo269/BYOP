from collections import deque


class MouthTracker:
    def __init__(self, history_size=10, calibration_frames=30):
        self.UPPER_LIP = 13
        self.LOWER_LIP = 14
        self.LEFT_MOUTH = 78
        self.RIGHT_MOUTH = 308

        self.history_size = history_size
        self.ratio_history = deque(maxlen=history_size)

        self.calibration_frames = calibration_frames
        self.calibration_values = []
        self.calibrated_baseline = None

    def get_mouth_state(self, face_points):
        upper_lip = face_points[self.UPPER_LIP]
        lower_lip = face_points[self.LOWER_LIP]
        left_mouth = face_points[self.LEFT_MOUTH]
        right_mouth = face_points[self.RIGHT_MOUTH]

        mouth_height = abs(lower_lip[1] - upper_lip[1])
        mouth_width = abs(right_mouth[0] - left_mouth[0])

        if mouth_width < 1:
            ratio = 0.0
        else:
            ratio = mouth_height / mouth_width

        self.ratio_history.append(ratio)
        smooth_ratio = sum(self.ratio_history) / len(self.ratio_history)

        if len(self.calibration_values) < self.calibration_frames:
            self.calibration_values.append(smooth_ratio)
            self.calibrated_baseline = sum(self.calibration_values) / len(self.calibration_values)
            mouth_state = "CALIBRATING"
            mouth_open = False
            lip_motion = False
        else:
            if self.calibrated_baseline is None:
                self.calibrated_baseline = smooth_ratio

            delta = smooth_ratio - self.calibrated_baseline

            mouth_open = delta > 0.10
            mouth_state = "OPEN" if mouth_open else "CLOSED"

            if len(self.ratio_history) >= 6:
                changes = 0
                hist = list(self.ratio_history)
                for i in range(1, len(hist)):
                    if abs(hist[i] - hist[i - 1]) > 0.015:
                        changes += 1
                lip_motion = changes >= 4
            else:
                lip_motion = False

        return {
            "mouth_state": mouth_state,
            "mouth_open": mouth_open,
            "mouth_height": mouth_height,
            "mouth_width": mouth_width,
            "mouth_ratio": round(ratio, 3),
            "smooth_ratio": round(smooth_ratio, 3),
            "baseline": round(self.calibrated_baseline, 3) if self.calibrated_baseline is not None else None,
            "lip_motion": lip_motion
        }