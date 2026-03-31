from collections import deque


class EyeTracker:
    def __init__(self, history_size=5, calibration_frames=30):
        self.LEFT_EYE_LEFT = 33
        self.LEFT_EYE_RIGHT = 133
        self.RIGHT_EYE_LEFT = 362
        self.RIGHT_EYE_RIGHT = 263

        self.LEFT_IRIS_POINTS = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS_POINTS = [473, 474, 475, 476, 477]

        self.history_size = history_size
        self.ratio_history = deque(maxlen=history_size)

        self.calibration_frames = calibration_frames
        self.calibration_values = []
        self.calibrated_center = None

    def _avg_point(self, points):
        x = sum(p[0] for p in points) / len(points)
        y = sum(p[1] for p in points) / len(points)
        return (x, y)

    def _calc_eye_ratio(self, eye_left, eye_right, iris_center):
        eye_width = abs(eye_right[0] - eye_left[0])
        if eye_width < 1:
            return 0.5
        iris_offset = iris_center[0] - eye_left[0]
        return iris_offset / eye_width

    def get_eye_gaze(self, face_points):
        left_eye_left = face_points[self.LEFT_EYE_LEFT]
        left_eye_right = face_points[self.LEFT_EYE_RIGHT]
        right_eye_left = face_points[self.RIGHT_EYE_LEFT]
        right_eye_right = face_points[self.RIGHT_EYE_RIGHT]

        left_iris_points = [face_points[i] for i in self.LEFT_IRIS_POINTS]
        right_iris_points = [face_points[i] for i in self.RIGHT_IRIS_POINTS]

        left_iris_center = self._avg_point(left_iris_points)
        right_iris_center = self._avg_point(right_iris_points)

        left_ratio = self._calc_eye_ratio(left_eye_left, left_eye_right, left_iris_center)
        right_ratio = self._calc_eye_ratio(right_eye_left, right_eye_right, right_iris_center)

        avg_ratio = (left_ratio + right_ratio) / 2.0

        self.ratio_history.append(avg_ratio)
        smooth_ratio = sum(self.ratio_history) / len(self.ratio_history)

        if len(self.calibration_values) < self.calibration_frames:
            self.calibration_values.append(smooth_ratio)
            self.calibrated_center = sum(self.calibration_values) / len(self.calibration_values)
            gaze = "CALIBRATING"
        else:
            if self.calibrated_center is None:
                self.calibrated_center = smooth_ratio

            diff = smooth_ratio - self.calibrated_center

            if diff < -0.08:
                gaze = "LEFT"
            elif diff > 0.08:
                gaze = "RIGHT"
            else:
                gaze = "CENTER"

        return {
            "gaze": gaze,
            "left_ratio": round(left_ratio, 3),
            "right_ratio": round(right_ratio, 3),
            "avg_ratio": round(avg_ratio, 3),
            "smooth_ratio": round(smooth_ratio, 3),
            "baseline": round(self.calibrated_center, 3) if self.calibrated_center is not None else None
        }