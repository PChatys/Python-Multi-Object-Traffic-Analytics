# Przykładowe filmy poddane analizie
# ==========================================================
# 'https://www.youtube.com/watch?v=MNn9qKG2UFI'
# 'https://www.youtube.com/watch?v=KBsqQez-O4w'
# 'https://www.youtube.com/watch?v=wqctLW0Hb_0'
# ==========================================================

# --- KROK 1: Instalacja (uruchom w terminalu przed startem skryptu) ---
# pip install ultralytics cap-from-youtube

import torch
import cv2
import numpy as np
from collections import deque, Counter
from ultralytics import YOLO
from cap_from_youtube import cap_from_youtube

# --- KROK 2: Konfiguracja ---
device = 0 if torch.cuda.is_available() else 'cpu'
print(f"Używam urządzenia: {device}")

# Link do filmu
youtube_url = 'https://www.youtube.com/watch?v=wqctLW0Hb_0'  # 'https://www.youtube.com/watch?v=wqctLW0Hb_0'
cap = cap_from_youtube(youtube_url, '720p')

# Model
model = YOLO('yolov8l.pt')

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

# Linia zliczania
line_y = int(h * 0.60)

output_path = "Analiza_ruchu.mp4"
video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), int(fps), (w, h))

final_counts = {
    'Auto osobowe': 0,
    'Wan / Dostawczy': 0,
    'Ciezarowka (TIR)': 0,
    'Autobus': 0,
    'Motocykl': 0
}

track_history = {}

# Zmienne KORKA
jam_frame_counter = 0
JAM_DURATION_THRESHOLD = 5.0 * fps
is_jam_active = False

print("Start...")
############################################
total_frames = 2700  # 1500
############################################

for frame_idx in range(total_frames):
    success, frame = cap.read()
    if not success:
        break

    current_video_time = frame_idx / fps
    if frame_idx % 50 == 0:
        print(f"Postęp: {(frame_idx / total_frames) * 100:.1f}%")

    results = model.track(frame, persist=True, verbose=False, conf=0.25, device=device, tracker="bytetrack.yaml")

    current_stopped_vehicles = 0

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()
        names = results[0].names

        for box, track_id, cls in zip(boxes, track_ids, clss):
            raw_name = names[cls]

            if raw_name not in ['car', 'truck', 'bus', 'motorcycle']:
                continue

            cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)

            # --- INICJALIZACJA ---
            if track_id not in track_history:
                # Ochrona przed respawnem na linii (40px)
                dist_to_line = abs(cy - line_y)
                is_already_counted = dist_to_line < 40

                track_history[track_id] = {
                    'class_buffer': deque(maxlen=20),
                    'locked_class': None,
                    'counted': is_already_counted,
                    'last_pos': (cx, cy),
                    'prev_cy': cy,
                    'stop_start_time': None,
                    'is_jammed': False,
                    'age': 0
                }

            track_history[track_id]['age'] += 1

            # --- 1. KLASYFIKACJA ---
            if track_history[track_id]['locked_class'] is not None:
                final_pl_name = track_history[track_id]['locked_class']
            else:
                box_h = box[3] - box[1]
                ratio_h = box_h / h

                corrected_class = raw_name

                if raw_name == 'bus':
                    if ratio_h < 0.15:
                        corrected_class = 'van'
                    else:
                        corrected_class = 'bus'

                elif raw_name == 'truck':
                    # Jeśli coś jest wykryte jako Truck, ale zajmuje mniej niż 33% wysokości ekranu
                    if ratio_h < 0.33:
                        corrected_class = 'van'
                    else:
                        corrected_class = 'truck'

                elif raw_name == 'car':
                    if ratio_h > 0.30:
                        corrected_class = 'van'

                track_history[track_id]['class_buffer'].append(corrected_class)
                most_common = Counter(track_history[track_id]['class_buffer']).most_common(1)[0][0]

                if most_common == 'car':
                    final_pl_name = 'Auto osobowe'
                elif most_common == 'van':
                    final_pl_name = 'Wan / Dostawczy'
                elif most_common == 'truck':
                    final_pl_name = 'Ciezarowka (TIR)'
                elif most_common == 'bus':
                    final_pl_name = 'Autobus'
                elif most_common == 'motorcycle':
                    final_pl_name = 'Motocykl'
                else:
                    final_pl_name = 'Nieznany'

            # --- 2. ZLICZANIE ---
            prev_y = track_history[track_id]['prev_cy']
            curr_y = cy

            cross_down = (prev_y < line_y and curr_y >= line_y)
            cross_up = (prev_y > line_y and curr_y <= line_y)

            if (cross_down or cross_up):
                if not track_history[track_id]['counted']:
                    MIN_AGE = 4

                    if track_history[track_id]['age'] > MIN_AGE:
                        final_counts[final_pl_name] += 1
                        track_history[track_id]['counted'] = True
                        track_history[track_id]['locked_class'] = final_pl_name
                    else:
                        pass

            track_history[track_id]['prev_cy'] = curr_y

            # --- 3. LOGIKA KORKA ---
            analysis_limit_y = h * 0.15
            color = (0, 255, 0)

            if cy > analysis_limit_y:
                last_p = track_history[track_id]['last_pos']
                movement = np.sqrt((cx - last_p[0])**2 + (cy - last_p[1])**2)
                track_history[track_id]['last_pos'] = (cx, cy)

                if movement < 2.0:  # STOI
                    if track_history[track_id]['stop_start_time'] is None:
                        track_history[track_id]['stop_start_time'] = current_video_time

                    elapsed = current_video_time - track_history[track_id]['stop_start_time']

                    if elapsed > 30.0:
                        color = (0, 255, 0)
                        track_history[track_id]['is_jammed'] = False
                    else:
                        color = (0, 0, 255)
                        track_history[track_id]['is_jammed'] = True
                        current_stopped_vehicles += 1
                else:
                    track_history[track_id]['stop_start_time'] = None
                    track_history[track_id]['is_jammed'] = False
                    color = (0, 255, 0)
            else:
                track_history[track_id]['stop_start_time'] = None

            # --- RYSOWANIE ---
            cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
            (tw, th), _ = cv2.getTextSize(final_pl_name, 0, 0.6, 1)
            cv2.rectangle(frame, (int(box[0]), int(box[1]) - 25), (int(box[0]) + tw, int(box[1])), color, -1)
            cv2.putText(frame, final_pl_name, (int(box[0]), int(box[1]) - 5), 0, 0.6, (255, 255, 255), 1)

    # --- STATUS KORKA ---
    if current_stopped_vehicles >= 3:
        jam_frame_counter += 1
    else:
        jam_frame_counter = 0
        is_jam_active = False

    if jam_frame_counter > JAM_DURATION_THRESHOLD:
        is_jam_active = True

    if is_jam_active:
        status_text = "WYKRYTO ZATOR / KOREK"
        status_bg = (0, 0, 255)
    else:
        status_text = "RUCH PLYNNY"
        status_bg = (0, 200, 0)

    cv2.rectangle(frame, (0, 0), (w, 50), status_bg, -1)
    cv2.putText(frame, status_text, (int(w / 2) - 150, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 60), (350, 280), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    cv2.putText(frame, "STATYSTYKI (OBA KIERUNKI):", (20, 90), 0, 0.7, (0, 255, 255), 2)
    y = 120
    for k, v in final_counts.items():
        cv2.putText(frame, f"{k}: {v}", (30, y), 0, 0.6, (255, 255, 255), 1)
        y += 25

    cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 0), 2)
    video_writer.write(frame)

cap.release()
video_writer.release()
print(f"Gotowe! Plik zapisany: {output_path}")