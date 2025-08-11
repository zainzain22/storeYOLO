# process_video.py

import cv2
import numpy as np
import csv
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from scipy.ndimage import gaussian_filter
from collections import defaultdict
from datetime import datetime, timedelta
import os

def process_video(video_path: str, output_csv_path: str, model_path="yolov8l.pt", camera_id="CAM01"):
    cap = cv2.VideoCapture(video_path)
    model = YOLO(model_path)
    tracker = DeepSort(max_age=10, n_init=10, max_cosine_distance=0.3, nn_budget=100, embedder="mobilenet")

    ret, first_frame = cap.read()
    if not ret:
        raise ValueError("Video tidak bisa dibuka atau kosong")

    frame_h, frame_w = first_frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)

    GRID_SCALE = 6
    FRAME_SKIP = 1
    MAX_FRAMES = 2000

    AREA_MAKANAN = [np.array([[597, 2], [599, 161], [1015, 379], [1098, 26], [996, 4]], dtype=np.int32).reshape((-1, 1, 2))]
    AREA_KASIR = [np.array([[-2, 75], [336, 65], [420, 650], [-2, 711]], dtype=np.int32).reshape((-1, 1, 2))]
    AREA_ELEKTRONIK = [np.array([[1131, 35], [1037, 395], [1276, 532], [1365, 340], [1361, 141]], dtype=np.int32).reshape((-1, 1, 2))]

    def point_in_polygon(point, polygon):
        return cv2.pointPolygonTest(polygon.reshape(-1, 2), point, False) >= 0

    log_data = []
    person_area_time = defaultdict(lambda: {"makanan": [], "kasir": [], "elektronik": []})

    frame_count = 0
    while cap.isOpened() and frame_count < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_SKIP == 0:
            results = model.predict(frame, conf=0.3, classes=[0])[0]
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()

            detections = [([int(x1), int(y1), int(x2 - x1), int(y2 - y1)], conf, 'head')
                        for (x1, y1, x2, y2), conf in zip(boxes, confs)]

            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                l, t, w, h = track.to_ltrb()
                x1, y1, x2, y2 = map(int, [l, t, l + w, t + h])
                cx = int((x1 + x2) / 2)
                cy = int(y1 + 0.25 * (y2 - y1))
                point = (cx, cy)

                area_id = None
                for area_name, polygons in {"makanan": AREA_MAKANAN, "kasir": AREA_KASIR, "elektronik": AREA_ELEKTRONIK}.items():
                    for poly in polygons:
                        if point_in_polygon(point, poly):
                            area_id = area_name
                            person_area_time[track_id][area_name].append(frame_count)
                            break
                    if area_id:
                        break

                timestamp = (datetime(2025, 1, 1) + timedelta(seconds=frame_count / fps)).isoformat(timespec='milliseconds')
                log_data.append({
                    "timestamp": timestamp,
                    "camera_id": camera_id,
                    "customer_id": track_id,
                    "frame_id": frame_count,
                    "x_coord": cx,
                    "y_coord": cy,
                    "area_id": area_id if area_id else "NULL"
                })

        frame_count += 1

    cap.release()

    with open(output_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "camera_id", "customer_id", "frame_id", "x_coord", "y_coord", "area_id"])
        writer.writeheader()
        writer.writerows(log_data)

    return output_csv_path
