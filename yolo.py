import cv2
from ultralytics import YOLO

# Cargar modelos
model_coco = YOLO("yolov8n.pt")  # COCO original
model_keys = YOLO("runs/detect/yolo_with_keys5/weights/best.pt")  # Keys

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara.")
    exit()

# Clases de interés (opcional)
target_classes = ['person', 'cell phone', 'keys']

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inferencia con ambos modelos
    results_coco = model_coco(frame, verbose=False)
    results_keys = model_keys(frame, verbose=False)

    # ---- Dibujar resultados COCO ----
    for result in results_coco:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            label = model_coco.names[cls]

            # Filtrado opcional
            if label not in target_classes:
                continue

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # ---- Dibujar resultados KEYS ----
    for result in results_keys:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            label = model_keys.names[cls]  # aquí será 'keys'

            # Filtrado opcional
            if label not in target_classes:
                continue

            # Color distinto para keys (opcional)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

    cv2.imshow("YOLOv8 COCO + KEYS", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
