from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict("test.jpg", conf=0.01)


print("Detections:", len(results[0].boxes))

# Show detected image
results[0].show()
