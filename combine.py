import json
import os
import time
from datetime import datetime
from typing import Optional

import cv2
import cloudinary
import cloudinary.uploader
import requests
from ultralytics import YOLO

MODEL_PATH = "Real.pt"
PERSON_CLASS = 1
PHONE_CLASS = 0

GRACE_PERIOD = 2.0
NOTIFICATION_PERIOD = 10.0
CONFIDENCE_THRESHOLD = 0.3

CHANNEL_ACCESS_TOKEN = ""
CAPTURE_DIR = "captures"

CLOUDINARY_CLOUD_NAME = os.getenv("CLOUDINARY_CLOUD_NAME", "")
CLOUDINARY_API_KEY = os.getenv("CLOUDINARY_API_KEY", "")
CLOUDINARY_API_SECRET = os.getenv("CLOUDINARY_API_SECRET", "")

cloudinary.config(
    cloud_name=CLOUDINARY_CLOUD_NAME,
    api_key=CLOUDINARY_API_KEY,
    api_secret=CLOUDINARY_API_SECRET,
    secure=True,
)


def broadcast_message(message: str, image_url: Optional[str] = None) -> bool:
    url = "https://api.line.me/v2/bot/message/broadcast"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {CHANNEL_ACCESS_TOKEN}",
    }
    messages = [{"type": "text", "text": message}]
    if image_url:
        messages.append(
            {
                "type": "image",
                "originalContentUrl": image_url,
                "previewImageUrl": image_url,
            }
        )

    data = {
        "messages": messages
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(data), timeout=10)
    except requests.RequestException as exc:
        print(f"Broadcast request failed: {exc}")
        return False

    if response.status_code == 200:
        print("Broadcast sent successfully.")
        return True

    print(f"Broadcast failed. Status code: {response.status_code}")
    print(response.text)
    return False


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def boxes_near_by_iou(box1, box2, iou_threshold=0.05):
    return compute_iou(box1, box2) >= iou_threshold


def capture_frame(frame) -> Optional[str]:
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    filename = f"phone_alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    filepath = os.path.join(CAPTURE_DIR, filename)
    if cv2.imwrite(filepath, frame):
        return filepath
    return None


def upload_to_cloudinary(capture_path: Optional[str]) -> Optional[str]:
    if not capture_path:
        return None

    try:
        result = cloudinary.uploader.upload(
            capture_path,
            folder="line_phone_alerts",
            resource_type="image",
        )
        return result.get("secure_url")
    except Exception as exc:
        print(f"Cloudinary upload failed: {exc}")
        return None


def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(0)

    total_near_time = 0.0
    near_start_time = None
    grace_end_time = None
    was_near = False
    notification_sent = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        boxes = results.boxes
        names = model.names

        persons = []
        phones = []

        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            label = f"{names[cls]} {conf:.2f}"

            if conf < CONFIDENCE_THRESHOLD:
                continue

            if cls == PERSON_CLASS:
                persons.append((xyxy, label))
            elif cls == PHONE_CLASS:
                phones.append((xyxy, label))

        raw_near = any(
            boxes_near_by_iou(person_box[0], phone_box[0])
            for person_box in persons
            for phone_box in phones
        )

        now = time.time()

        if raw_near:
            grace_end_time = None
            if not was_near:
                near_start_time = now
            was_near = True
        else:
            if was_near:
                if grace_end_time is None:
                    grace_end_time = now + GRACE_PERIOD
                if now >= grace_end_time:
                    total_near_time = 0.0
                    was_near = False
                    grace_end_time = None
                    near_start_time = None
                    notification_sent = False

        if was_near and near_start_time:
            current_session = now - near_start_time
        else:
            current_session = 0.0

        display_time = total_near_time + current_session

        for (xyxy, label) in persons:
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

        for (xyxy, label) in phones:
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
            )

        if was_near and grace_end_time is None:
            status_text = "Near phone: YES"
            status_color = (0, 255, 0)
        elif was_near and grace_end_time is not None:
            remaining = max(0, grace_end_time - now)
            status_text = f"Near phone: GRACE ({remaining:.1f}s)"
            status_color = (0, 215, 255)
        else:
            status_text = "Near phone: NO"
            status_color = (0, 0, 255)

        cv2.putText(
            frame,
            status_text,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            status_color,
            2,
        )
        cv2.putText(
            frame,
            f"Total time: {display_time:.1f}s",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2,
        )

        if display_time >= NOTIFICATION_PERIOD and not notification_sent:
            capture_path = capture_frame(frame)
            image_url = upload_to_cloudinary(capture_path)
            message = (
                f"Phone usage alert: person near phone for {display_time:.1f}s "
                f"(threshold {NOTIFICATION_PERIOD:.1f}s)."
            )
            if image_url:
                if broadcast_message(message, image_url=image_url):
                    notification_sent = True
            else:
                fallback = f"{message} Cloudinary upload failed, sent without image."
                if broadcast_message(fallback):
                    notification_sent = True

        cv2.imshow("YOLO Proximity Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if was_near and near_start_time:
        end = grace_end_time - GRACE_PERIOD if grace_end_time else time.time()
        total_near_time += end - near_start_time

    cap.release()
    cv2.destroyAllWindows()
    print(f"Total time person was near phone: {total_near_time:.2f} seconds")


if __name__ == "__main__":
    main()
