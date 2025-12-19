from ultralytics import YOLO
import cv2

# Load the pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')  # 'n' = nano (fast, small), use 'yolov8s.pt' for better accuracy

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run YOLO detection
    results = model(frame)

    # Draw boxes on frame
    for r in results:
        annotated_frame = r.plot()  # Draw boxes
    
    # Show the frame
    cv2.imshow('YOLO Object Detection', annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
