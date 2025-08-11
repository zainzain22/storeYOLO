import cv2
import numpy as np
import csv
import os
import matplotlib.pyplot as plt
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from scipy.ndimage import gaussian_filter
from collections import defaultdict
from datetime import datetime, timedelta

def process_video_with_heatmap(
    video_path: str,
    output_csv_path: str,
    output_heatmap_path: str,
    model_path="yolov8l.pt",
    camera_id="CAM01",
    frame_skip=1,
    grid_scale=6,
    max_frames=2000,
    alpha=0.6
):
    cap = cv2.VideoCapture(video_path)
    model = YOLO(model_path)
    tracker = DeepSort(max_age=10, n_init=10, max_cosine_distance=0.3,
                       nn_budget=100, embedder="mobilenet")

    ret, first_frame = cap.read()
    if not ret:
        raise ValueError("Video tidak bisa dibuka atau kosong")

    frame_h, frame_w = first_frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Area poligon
    AREA_MAKANAN = [np.array([[597, 2], [599, 161], [1015, 379],
                              [1098, 26], [996, 4]], dtype=np.int32).reshape((-1, 1, 2))]
    AREA_KASIR = [np.array([[-2, 75], [336, 65], [420, 650],
                            [-2, 711]], dtype=np.int32).reshape((-1, 1, 2))]
    AREA_ELEKTRONIK = [np.array([[1131, 35], [1037, 395], [1276, 532],
                                 [1365, 340], [1361, 141]], dtype=np.int32).reshape((-1, 1, 2))]

    def point_in_polygon(point, polygon):
        return cv2.pointPolygonTest(polygon.reshape(-1, 2), point, False) >= 0

    log_data = []
    person_area_time = defaultdict(lambda: {"makanan": [], "kasir": [], "elektronik": []})

    # Heatmap array
    heatmap = np.zeros((frame_h // grid_scale, frame_w // grid_scale), dtype=np.float32)

    frame_count = 0
    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_skip == 0:
            results = model.predict(frame, conf=0.3, classes=[0])[0]
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()

            detections = [([int(x1), int(y1), int(x2 - x1), int(y2 - y1)], conf, 'person')
                          for (x1, y1, x2, y2), conf in zip(boxes, confs)]

            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                l, t, w, h = track.to_ltrb()
                x1, y1, x2, y2 = map(int, [l, t, l + w, t + h])
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Update heatmap grid
                grid_x = cx // grid_scale
                grid_y = cy // grid_scale
                if 0 <= grid_x < heatmap.shape[1] and 0 <= grid_y < heatmap.shape[0]:
                    heatmap[grid_y, grid_x] += 1

                # Area check
                area_id = None
                for area_name, polygons in {"makanan": AREA_MAKANAN, "kasir": AREA_KASIR, "elektronik": AREA_ELEKTRONIK}.items():
                    for poly in polygons:
                        if point_in_polygon((cx, cy), poly):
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

    # Save CSV log
    with open(output_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "camera_id", "customer_id", "frame_id", "x_coord", "y_coord", "area_id"])
        writer.writeheader()
        writer.writerows(log_data)

    # Generate heatmap image
    heatmap_blurred = gaussian_filter(heatmap, sigma=5.0)
    heatmap_upscaled = cv2.resize(heatmap_blurred, (frame_w, frame_h), interpolation=cv2.INTER_CUBIC)
    heatmap_normalized = heatmap_upscaled / np.max(heatmap_upscaled) if np.max(heatmap_upscaled) > 0 else heatmap_upscaled
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_normalized), cv2.COLORMAP_TURBO)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(heatmap_color, alpha, cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), 1 - alpha, 0)
    for poly, color in [(AREA_KASIR, (0, 0, 255)), (AREA_MAKANAN, (0, 255, 0)), (AREA_ELEKTRONIK, (255, 0, 0))]:
        for p in poly:
            cv2.polylines(overlay, [p], isClosed=True, color=color, thickness=3)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(overlay)
    ax.set_title("Heatmap + Area Mapping")
    ax.axis('off')

    sm = plt.cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', shrink=0.8)
    cbar.set_label('Tingkat Keramaian')

    plt.savefig(output_heatmap_path, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"CSV tersimpan di: {output_csv_path}")
    print(f"Heatmap tersimpan di: {output_heatmap_path}")

    return output_csv_path, output_heatmap_path
