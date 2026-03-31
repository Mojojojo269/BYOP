class CheatingDetector:
    def __init__(self, suspicious_threshold=20, cheating_threshold=50):
        self.suspicious_threshold = suspicious_threshold
        self.cheating_threshold = cheating_threshold

        self.left_counter = 0
        self.right_counter = 0
        self.down_counter = 0
        self.no_face_counter = 0
        self.eye_left_counter = 0
        self.eye_right_counter = 0
        self.mouth_open_counter = 0
        self.lip_motion_counter = 0

    def reset_all_counters(self):
        self.left_counter = 0
        self.right_counter = 0
        self.down_counter = 0
        self.eye_left_counter = 0
        self.eye_right_counter = 0
        self.mouth_open_counter = 0
        self.lip_motion_counter = 0

    def update(
        self,
        face_detected,
        horizontal="CENTER",
        vertical="CENTER",
        eye_gaze="CENTER",
        mouth_open=False,
        lip_motion=False,
    ):
        if not face_detected:
            self.no_face_counter += 1
            self.reset_all_counters()
        else:
            self.no_face_counter = 0

            self.left_counter = self.left_counter + 1 if horizontal == "LEFT" else 0
            self.right_counter = self.right_counter + 1 if horizontal == "RIGHT" else 0
            self.down_counter = self.down_counter + 1 if vertical == "DOWN" else 0

            self.eye_left_counter = self.eye_left_counter + 1 if eye_gaze == "LEFT" else 0
            self.eye_right_counter = self.eye_right_counter + 1 if eye_gaze == "RIGHT" else 0
            self.mouth_open_counter = self.mouth_open_counter + 1 if mouth_open else 0
            self.lip_motion_counter = self.lip_motion_counter + 1 if lip_motion else 0

        weighted_score = max(
            self.left_counter * 2,
            self.right_counter * 2,
            self.down_counter * 2,
            self.no_face_counter * 2,
            self.eye_left_counter * 3,
            self.eye_right_counter * 3,
            self.mouth_open_counter * 2,
            self.lip_motion_counter * 3,
        )

        if weighted_score >= self.cheating_threshold:
            status = "CHEATING ALERT"
        elif weighted_score >= self.suspicious_threshold:
            status = "SUSPICIOUS ACTIVITY"
        else:
            status = "NORMAL"

        return {
            "status": status,
            "weighted_score": weighted_score,
            "left_counter": self.left_counter,
            "right_counter": self.right_counter,
            "down_counter": self.down_counter,
            "no_face_counter": self.no_face_counter,
            "eye_left_counter": self.eye_left_counter,
            "eye_right_counter": self.eye_right_counter,
            "mouth_open_counter": self.mouth_open_counter,
            "lip_motion_counter": self.lip_motion_counter,
        }