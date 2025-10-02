from ultralytics import YOLO

# Load a pretrained YOLO model (recommended for training)
model = YOLO("yolo11s.pt")

# Train the model using the 'coco8.yaml' dataset for 3 epochs
model.train(data="yewa.yaml", epochs=100, patience=25)

# Save model
model.export(format="onnx")

# # Perform object detection on an image using the model
# results = model("https://ultralytics.com/images/bus.jpg")
# print(results)