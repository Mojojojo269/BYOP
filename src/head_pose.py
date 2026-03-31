class HeadPoseEstimator:
    def __init__(self, horizontal_threshold=15, vertical_threshold=20):
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold

    def estimate_direction(self, face_points):
        nose = face_points[1]
        left_face = face_points[234]
        right_face = face_points[454]
        top_face = face_points[10]
        bottom_face = face_points[152]

        face_center_x = (left_face[0] + right_face[0]) // 2
        face_center_y = (top_face[1] + bottom_face[1]) // 2

        dx = nose[0] - face_center_x
        dy = nose[1] - face_center_y

        if dx < -self.horizontal_threshold:
            horizontal = "LEFT"
        elif dx > self.horizontal_threshold:
            horizontal = "RIGHT"
        else:
            horizontal = "CENTER"

        if dy > self.vertical_threshold:
            vertical = "DOWN"
        elif dy < -self.vertical_threshold:
            vertical = "UP"
        else:
            vertical = "CENTER"

        return {
            "horizontal": horizontal,
            "vertical": vertical,
            "dx": dx,
            "dy": dy
        }