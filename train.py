from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=640,
    batch=16,
    name="yolo_with_keys",
    freeze=5,  # Mantiene conocimiento previo
    lr0=0.01  # Learning rate bajo
)