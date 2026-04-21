#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TESISFINAL.py
Robot seguidor con selección dinámica de clase objetivo
"""

import argparse, sys, time
from pathlib import Path
from datetime import datetime
import cv2, numpy as np

# ---- Coral TPU ----
try:
    from pycoral.adapters import common, detect
    from pycoral.utils.edgetpu import make_interpreter
except Exception as e:
    print("[ERROR] pycoral no disponible:", e)
    sys.exit(1)

# ---- PiCar-X ----
try:
    from picarx import Picarx
except Exception as e:
    print("[ERROR] picarx no disponible:", e)
    sys.exit(1)

# ================= PARÁMETROS =================
STEER_MAX_DEG = 30
KP_STEER = 28.0
DEADBAND_X = 0.10
STEER_OFFSET = 5
SPEED_MIN = 16

US_TRIG = "D2"
US_ECHO = "D3"
US_STOP_CM = 20.0
US_ALPHA = 0.3
US_SAMPLES = 3

LOG_EVERY = 10

# ================= FUNCIONES =================
def clamp(v, lo, hi):
    return max(lo, min(v, hi))

def load_labels(path):
    labels = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            first = line.split(" ", 1)[0]
            if first.isdigit():
                idx, name = line.split(" ", 1)
                labels[int(idx)] = name.strip()
            else:
                labels[i] = line
    return labels

# ================= MAIN =================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--target-label", type=str, default="person")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    print(f"[INFO] Clase objetivo seleccionada: {args.target_label}")

    labels = load_labels(args.labels)

    interpreter = make_interpreter(args.model)
    interpreter.allocate_tensors()
    in_w, in_h = common.input_size(interpreter)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        print("No se pudo abrir la cámara")
        sys.exit(1)

    px = Picarx(ultrasonic_pins=[US_TRIG, US_ECHO])
    px.set_dir_servo_angle(0)
    px.stop()

    # -------- MÉTRICAS --------
    frames_detectados = 0
    frames_totales = 0

    log_file = Path("registro_experimental.csv")
    log_file.write_text(
        "frame_id,timestamp,target_label,"
        "xmin,ymin,xmax,ymax,score,"
        "error_ex,steer_angle,US_cm,infer_time_ms,detection_flag\n"
    )

    frame_id = 0
    us_filt = None

    def read_us():
        nonlocal us_filt
        vals = []
        for _ in range(US_SAMPLES):
            d = px.ultrasonic.read()
            if d:
                vals.append(d)
        if not vals:
            return None
        med = float(np.median(vals))
        us_filt = med if us_filt is None else (1 - US_ALPHA) * us_filt + US_ALPHA * med
        return us_filt

    try:
        while True:

            ok, frame = cap.read()
            if not ok:
                continue

            h, w = frame.shape[:2]

            # -------- INFERENCIA --------
            persons = []
            t0 = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (in_w, in_h))
            common.set_input(interpreter, resized)
            interpreter.invoke()

            infer_time = (time.time() - t0) * 1000

            for o in detect.get_objects(interpreter, args.threshold):
                label_name = str(labels.get(o.id, "")).lower()
                if label_name == args.target_label.lower():
                    persons.append(o)

            # -------- MÉTRICAS --------
            frames_totales += 1
            detection_flag = 1 if persons else 0
            if persons:
                frames_detectados += 1

            steer_deg = 0.0
            err_x = 0.0
            x0 = y0 = x1 = y1 = 0
            score = 0.0

            if persons:

                best = max(persons, key=lambda o: (o.bbox.ymax - o.bbox.ymin))

                sx, sy = w / float(in_w), h / float(in_h)
                x0 = int(best.bbox.xmin * sx)
                y0 = int(best.bbox.ymin * sy)
                x1 = int(best.bbox.xmax * sx)
                y1 = int(best.bbox.ymax * sy)
                score = best.score

                cx = 0.5 * (x0 + x1)
                err_x = (cx - w / 2) / (w / 2)

                steer_deg = KP_STEER * err_x + STEER_OFFSET
                if abs(err_x) < DEADBAND_X:
                    steer_deg = 0

                steer_deg = clamp(steer_deg, -STEER_MAX_DEG, STEER_MAX_DEG)

                px.set_dir_servo_angle(steer_deg)
                px.forward(SPEED_MIN)

            else:
                px.stop()

            dcm = read_us()
            if dcm and dcm <= US_STOP_CM:
                px.stop()

            # -------- CSV --------
            if frame_id % LOG_EVERY == 0:
                with log_file.open("a") as f:
                    f.write(
                        f"{frame_id},{datetime.now().isoformat()},"
                        f"{args.target_label},"
                        f"{x0},{y0},{x1},{y1},{score:.3f},"
                        f"{err_x:.4f},{steer_deg:.2f},"
                        f"{dcm if dcm else -1},"
                        f"{infer_time:.2f},{detection_flag}\n"
                    )

            # -------- DISPLAY --------
            if args.display:
                if persons:
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.imshow("TESISFINAL", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

    except KeyboardInterrupt:
        pass

    finally:
        px.stop()
        cap.release()
        cv2.destroyAllWindows()

        if frames_totales > 0:
            precision_promedio = frames_detectados / frames_totales
            print("\n----------- RESULTADOS -----------")
            print(f"Frames totales: {frames_totales}")
            print(f"Frames detectados: {frames_detectados}")
            print(f"Precisión promedio: {precision_promedio:.4f}")
            print("----------------------------------")

if __name__ == "__main__":
    main()
