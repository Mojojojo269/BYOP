import os
import time
from datetime import datetime
import numpy as np

import cv2

from eye_tracker import EyeTracker
from mouth_tracker import MouthTracker
from face_tracker import FaceTracker
from head_pose import HeadPoseEstimator
from decision_logic import CheatingDetector
from logger import IncidentLogger


# ================== UI THEME ==================
BG_DARK = (20, 20, 24)
PANEL_DARK = (30, 30, 36)
PANEL_LIGHT = (40, 40, 48)

TEXT_MAIN = (245, 245, 245)
TEXT_SUB = (190, 200, 210)

ACCENT_CYAN = (255, 255, 0)   # cyan in BGR
ACCENT_BLUE = (255, 170, 60)
ACCENT_TEAL = (220, 255, 80)

SUCCESS = (80, 220, 120)
WARNING = (0, 210, 255)
DANGER = (80, 80, 255)
BORDER = (100, 120, 150)
# =============================================


WINDOW_NAME = "Smart Exam Cheating Detection System"
SESSION_ID = "EXAM-001"


def get_status_color(status):
    if status == "NORMAL":
        return SUCCESS
    elif status == "SUSPICIOUS ACTIVITY":
        return WARNING
    return DANGER


def format_elapsed_time(start_time):
    elapsed = int(time.time() - start_time)
    hours = elapsed // 3600
    minutes = (elapsed % 3600) // 60
    seconds = elapsed % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_alert_screenshot(frame):
    os.makedirs("screenshots", exist_ok=True)
    filename = datetime.now().strftime("screenshots/alert_%Y%m%d_%H%M%S.jpg")
    cv2.imwrite(filename, frame)
    return filename


def draw_panel(frame, x1, y1, x2, y2, color=PANEL_DARK, alpha=0.82, border_color=BORDER):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1)

    corner_len = 16
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), ACCENT_CYAN, 2)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), ACCENT_CYAN, 2)

    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), ACCENT_CYAN, 2)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), ACCENT_CYAN, 2)

    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), ACCENT_CYAN, 2)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), ACCENT_CYAN, 2)

    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), ACCENT_CYAN, 2)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), ACCENT_CYAN, 2)


def draw_header(frame, width):
    draw_panel(frame, 10, 10, width - 10, 60, color=PANEL_DARK, alpha=0.88)
    cv2.putText(
        frame,
        "SMART EXAM MONITORING AI",
        (28, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        TEXT_MAIN,
        2
    )
    cv2.putText(
        frame,
        "Real-Time Vision Surveillance Console",
        (430, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        ACCENT_CYAN,
        1
    )


def draw_footer(frame, width, height):
    draw_panel(frame, 10, height - 45, width - 10, height - 10, color=PANEL_DARK, alpha=0.88)
    cv2.putText(
        frame,
        "SYSTEM ACTIVE  |  Press Q to Quit  |  Live Monitoring Enabled",
        (25, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        TEXT_SUB,
        1
    )


def draw_alert_banner(frame, width, status, reason):
    if status == "CHEATING ALERT":
        color = DANGER
        text = "HIGH RISK EVENT DETECTED"
    elif status == "SUSPICIOUS ACTIVITY":
        color = WARNING
        text = "SUSPICIOUS BEHAVIOR DETECTED"
    else:
        return

    draw_panel(frame, 20, 78, width - 380, 130, color=(35, 35, 40), alpha=0.90, border_color=color)
    cv2.putText(
        frame,
        text,
        (40, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        color,
        2
    )
    if reason:
        cv2.putText(
            frame,
            reason[:70],
            (40, 126),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            TEXT_SUB,
            1
        )


def draw_face_box_and_markers(frame, face_points):
    xs = [p[0] for p in face_points]
    ys = [p[1] for p in face_points]

    x_min, x_max = max(min(xs) - 12, 0), min(max(xs) + 12, frame.shape[1])
    y_min, y_max = max(min(ys) - 12, 0), min(max(ys) + 12, frame.shape[0])

    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), ACCENT_CYAN, 1)

    c = 18
    for (x, y, sx, sy) in [
        (x_min, y_min, 1, 1),
        (x_max, y_min, -1, 1),
        (x_min, y_max, 1, -1),
        (x_max, y_max, -1, -1),
    ]:
        cv2.line(frame, (x, y), (x + sx * c, y), ACCENT_CYAN, 2)
        cv2.line(frame, (x, y), (x, y + sy * c), ACCENT_CYAN, 2)

    nose = face_points[1]
    left_face = face_points[234]
    right_face = face_points[454]
    top_face = face_points[10]
    bottom_face = face_points[152]

    face_center = (
        (left_face[0] + right_face[0]) // 2,
        (top_face[1] + bottom_face[1]) // 2
    )

    cv2.circle(frame, nose, 5, DANGER, -1)
    cv2.circle(frame, face_center, 5, ACCENT_CYAN, -1)
    cv2.line(frame, face_center, nose, TEXT_MAIN, 2)


def draw_scanner_overlay(frame):
    h, w = frame.shape[:2]

    for y in range(0, h, 6):
        cv2.line(frame, (0, y), (w, y), (25, 25, 30), 1)

    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (70, 70, 90), 1)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (70, 70, 90), 1)


def draw_dashboard(frame, data, x_start, width, height):
    draw_panel(frame, x_start, 72, x_start + width, height - 52, color=PANEL_DARK, alpha=0.90)

    y = 102

    cv2.putText(frame, "AI DASHBOARD", (x_start + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, TEXT_MAIN, 2)
    y += 30

    cv2.putText(frame, "Live Analytics + Behavioral Signals", (x_start + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, ACCENT_CYAN, 1)
    y += 30

    status_color = get_status_color(data["status"])
    draw_panel(frame, x_start + 16, y - 18, x_start + width - 16, y + 18,
               color=PANEL_LIGHT, alpha=0.95, border_color=status_color)

    cv2.putText(frame, f'STATUS: {data["status"]}', (x_start + 28, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2)
    y += 48

    info_lines = [
        ("Session", data["session_id"]),
        ("Time", data["current_time"]),
        ("Duration", data["duration"]),
        ("Faces", str(data["face_count"])),
        ("Head", data["head_direction"]),
        ("Eyes", data["eye_gaze"]),
        ("Mouth", data["mouth_state"]),
        ("Lip Motion", str(data["lip_motion"])),
        ("Reason", data["reason"]),
        ("Score", f'{data["suspicion_score"]}/100'),
        ("Suspicious", str(data["suspicious_events"])),
        ("Alerts", str(data["cheating_alerts"])),
    ]

    for label, value in info_lines:
        cv2.putText(frame, f"{label}:", (x_start + 22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_SUB, 1)
        cv2.putText(frame, str(value)[:24], (x_start + 150, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_MAIN, 2)
        y += 28

    y += 8
    cv2.putText(frame, "RISK METER", (x_start + 22, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_MAIN, 2)

    bar_x1 = x_start + 22
    bar_y1 = y + 15
    bar_x2 = x_start + width - 22
    bar_y2 = y + 40

    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (60, 60, 70), -1)

    filled_width = int((data["suspicion_score"] / 100) * (bar_x2 - bar_x1))
    score_color = SUCCESS
    if data["suspicion_score"] >= 40:
        score_color = WARNING
    if data["suspicion_score"] >= 70:
        score_color = DANGER

    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + filled_width, bar_y2), score_color, -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), BORDER, 1)


def show_startup_screen(cap):
    start_time = time.time()
    duration = 3.0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((650, 1100, 3), dtype=np.uint8)

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        dark = np.zeros_like(frame)
        frame = cv2.addWeighted(frame, 0.25, dark, 0.75, 0)

        draw_panel(frame, 70, 100, w - 70, h - 100, color=PANEL_DARK, alpha=0.93, border_color=ACCENT_CYAN)

        cv2.putText(frame, "SMART EXAM MONITORING AI", (120, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, TEXT_MAIN, 3)

        cv2.putText(frame, "Computer Vision Based Behavioral Surveillance", (140, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, ACCENT_CYAN, 2)

        cv2.putText(frame, "[+] Initializing camera stream", (180, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, TEXT_MAIN, 2)
        cv2.putText(frame, "[+] Loading landmark tracker", (180, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, TEXT_MAIN, 2)
        cv2.putText(frame, "[+] Booting analytics dashboard", (180, 480),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, TEXT_MAIN, 2)

        dots = "." * (int((time.time() - start_time) * 3) % 4)
        cv2.putText(frame, f"Launching{dots}", (420, 560),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, WARNING, 2)

        cv2.putText(frame, "BYOP | Vision Intelligence Interface", (300, 620),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_SUB, 1)

        cv2.imshow(WINDOW_NAME, frame)

        if time.time() - start_time > duration:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False

    return True


def normalize_mouth_output(mouth_info):
    mouth_state = "N/A"
    lip_motion = False
    mouth_open_bool = False

    if "mouth_state" in mouth_info:
        mouth_state = str(mouth_info["mouth_state"])
        mouth_open_bool = mouth_state.upper() == "OPEN"

    if "mouth_open" in mouth_info:
        mouth_open_bool = bool(mouth_info["mouth_open"])
        mouth_state = "OPEN" if mouth_open_bool else "CLOSED"

    lip_motion = bool(mouth_info.get("lip_motion", False))

    return mouth_state, mouth_open_bool, lip_motion


def update_streak(streaks, key, active):
    if active:
        streaks[key] += 1
    else:
        streaks[key] = 0


def evaluate_behavior(face_count, head_horizontal, head_vertical, eye_gaze, mouth_open, lip_motion, streaks):
    multiple_faces = face_count > 1

    eye_left = eye_gaze == "LEFT"
    eye_right = eye_gaze == "RIGHT"
    eye_center = eye_gaze in ("CENTER", "CALIBRATING", "N/A")
    head_left = head_horizontal == "LEFT"
    head_right = head_horizontal == "RIGHT"
    head_down = head_vertical == "DOWN"

    suspicious_left = (head_left and eye_left) or (eye_left and not head_right)
    suspicious_right = (head_right and eye_right) or (eye_right and not head_left)
    suspicious_down = head_down and (not eye_center or streaks["head_down"] >= 12)
    suspicious_lips = lip_motion and mouth_open

    update_streak(streaks, "head_left", head_left)
    update_streak(streaks, "head_right", head_right)
    update_streak(streaks, "head_down", head_down)
    update_streak(streaks, "eye_left", eye_left)
    update_streak(streaks, "eye_right", eye_right)
    update_streak(streaks, "combined_left", suspicious_left)
    update_streak(streaks, "combined_right", suspicious_right)
    update_streak(streaks, "combined_down", suspicious_down)
    update_streak(streaks, "lip_motion", suspicious_lips)
    update_streak(streaks, "multiple_faces", multiple_faces)
    update_streak(streaks, "eyes_center", eye_center)

    score = 0
    reason = "Normal on-screen behavior"
    status = "NORMAL"

    if streaks["multiple_faces"] >= 8:
        score = 85 if streaks["multiple_faces"] >= 18 else 55
        reason = "Multiple faces visible"
        status = "CHEATING ALERT" if streaks["multiple_faces"] >= 18 else "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["combined_left"] >= 12:
        score = 80 if streaks["combined_left"] >= 24 else 52
        reason = "Persistent left-side off-screen gaze"
        status = "CHEATING ALERT" if streaks["combined_left"] >= 24 else "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["combined_right"] >= 12:
        score = 80 if streaks["combined_right"] >= 24 else 52
        reason = "Persistent right-side off-screen gaze"
        status = "CHEATING ALERT" if streaks["combined_right"] >= 24 else "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["combined_down"] >= 18:
        score = 75 if streaks["combined_down"] >= 35 else 48
        reason = "Looking downward for too long"
        status = "CHEATING ALERT" if streaks["combined_down"] >= 35 else "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["eye_left"] >= 18:
        score = 44
        reason = "Eyes repeatedly drifting left"
        status = "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["eye_right"] >= 18:
        score = 44
        reason = "Eyes repeatedly drifting right"
        status = "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["lip_motion"] >= 22:
        score = 42
        reason = "Persistent lip motion detected"
        status = "SUSPICIOUS ACTIVITY"
        return status, score, reason

    if streaks["eyes_center"] >= 6:
        score = 8
        reason = "Eyes remain on screen"
        status = "NORMAL"
        return status, score, reason

    return status, score, reason


def main():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("screenshots", exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    if not show_startup_screen(cap):
        cap.release()
        cv2.destroyAllWindows()
        return

    tracker = FaceTracker()
    pose_estimator = HeadPoseEstimator(horizontal_threshold=22, vertical_threshold=26)
    detector = CheatingDetector(suspicious_threshold=20, cheating_threshold=50)
    eye_tracker = EyeTracker()
    mouth_tracker = MouthTracker()
    logger = IncidentLogger()

    start_time = time.time()
    last_logged_status = ""
    last_screenshot_status = ""
    suspicious_events = 0
    cheating_alerts = 0

    no_face_streak = 0
    streaks = {
        "head_left": 0,
        "head_right": 0,
        "head_down": 0,
        "eye_left": 0,
        "eye_right": 0,
        "combined_left": 0,
        "combined_right": 0,
        "combined_down": 0,
        "lip_motion": 0,
        "multiple_faces": 0,
        "eyes_center": 0,
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        results = tracker.process_frame(frame)
        faces = tracker.get_landmarks(frame, results)

        details = ""
        head_direction = "N/A"
        eye_gaze = "N/A"
        mouth_state = "N/A"
        lip_motion = False
        mouth_open_bool = False
        reason = "Normal monitoring"

        if len(faces) == 0:
            no_face_streak += 1
            detection_result = detector.update(face_detected=False)
            details = "No face detected"

            if no_face_streak >= 20:
                status = "SUSPICIOUS ACTIVITY"
                suspicion_score = 45 if no_face_streak < 40 else 82
                reason = "Face missing from frame"
                if no_face_streak >= 40:
                    status = "CHEATING ALERT"
            else:
                status = "NORMAL"
                suspicion_score = 10

        else:
            no_face_streak = 0

            face = faces[0]
            head_info = pose_estimator.estimate_direction(face)
            eye_info = eye_tracker.get_eye_gaze(face)
            mouth_info = mouth_tracker.get_mouth_state(face)

            eye_gaze = eye_info.get("gaze", "N/A")
            mouth_state, mouth_open_bool, lip_motion = normalize_mouth_output(mouth_info)

            detection_result = detector.update(
                face_detected=True,
                horizontal=head_info["horizontal"],
                vertical=head_info["vertical"],
                eye_gaze=("CENTER" if eye_gaze == "CALIBRATING" else eye_gaze),
                mouth_open=mouth_open_bool,
                lip_motion=lip_motion
            )

            head_direction = f'{head_info["horizontal"]}, {head_info["vertical"]}'

            status, suspicion_score, reason = evaluate_behavior(
                face_count=len(faces),
                head_horizontal=head_info["horizontal"],
                head_vertical=head_info["vertical"],
                eye_gaze=eye_gaze,
                mouth_open=mouth_open_bool,
                lip_motion=lip_motion,
                streaks=streaks,
            )

            details = (
                f'Head: {head_direction} | '
                f'dx={head_info["dx"]}, dy={head_info["dy"]} | '
                f'Eye: {eye_gaze} | '
                f'Mouth: {mouth_state} | '
                f'LipMotion: {lip_motion} | '
                f'Reason: {reason}'
            )

            if "smooth_ratio" in eye_info:
                details += f' | EyeSmooth={eye_info["smooth_ratio"]}'

            if "smooth_ratio" in mouth_info:
                details += f' | MouthSmooth={mouth_info["smooth_ratio"]}'

            draw_face_box_and_markers(frame, face)

        multiple_faces = len(faces) > 1
        if multiple_faces:
            details += " | Multiple faces detected"

        if status != "NORMAL" and status != last_logged_status:
            logger.log(status, details)

            if status == "SUSPICIOUS ACTIVITY":
                suspicious_events += 1
            elif status == "CHEATING ALERT":
                cheating_alerts += 1

            last_logged_status = status
        elif status == "NORMAL":
            last_logged_status = ""

        if status == "CHEATING ALERT" and status != last_screenshot_status:
            screenshot_path = save_alert_screenshot(frame)
            logger.log("SCREENSHOT_SAVED", screenshot_path)
            last_screenshot_status = status
        elif status != "CHEATING ALERT":
            last_screenshot_status = ""

        draw_header(frame, width)
        draw_footer(frame, width, height)
        draw_alert_banner(frame, width, status, reason)
        draw_scanner_overlay(frame)

        dashboard_data = {
            "status": status,
            "session_id": SESSION_ID,
            "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration": format_elapsed_time(start_time),
            "face_count": len(faces),
            "head_direction": head_direction,
            "eye_gaze": eye_gaze,
            "mouth_state": mouth_state,
            "lip_motion": str(lip_motion),
            "reason": reason,
            "suspicion_score": suspicion_score,
            "suspicious_events": suspicious_events,
            "cheating_alerts": cheating_alerts,
        }

        dashboard_width = 360
        draw_dashboard(frame, dashboard_data, width - dashboard_width - 12, dashboard_width, height)

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()