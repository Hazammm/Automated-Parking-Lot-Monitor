import cv2
import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
import numpy as np

class ParkingDetector:
    def __init__(self):
        # Load lightweight MobileNetV3 SSD model for object detection
        print("Loading PyTorch object detection model...")
        self.weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = ssdlite320_mobilenet_v3_large(weights=self.weights)
        self.model.eval()
        
        # COCO class mapping: 3 is 'car', 4 is 'motorcycle', 6 is 'bus', 8 is 'truck'
        self.vehicle_classes = [3, 4, 6, 8]
        
        # Check for GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded successfully on {self.device}!")

    def preprocess_frame(self, frame):
        # Convert BGR (OpenCV format) to RGB and normalize for PyTorch
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Convert to tensor and scale to [0, 1]
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    def get_vehicle_boxes(self, frame, confidence_threshold=0.3):
        # Preprocess frame and run prediction
        tensor = self.preprocess_frame(frame)
        with torch.no_grad():
            predictions = self.model(tensor)[0]
        
        boxes = predictions['boxes'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        
        # Filter for vehicles with high confidence
        vehicle_boxes = []
        for box, label, score in zip(boxes, labels, scores):
            if label in self.vehicle_classes and score >= confidence_threshold:
                vehicle_boxes.append(box.astype(int))
                
        return vehicle_boxes

    def check_overlap(self, slot_box, vehicle_boxes):
        # Checks if a slot box overlaps with any vehicle box
        # slot_box format: [x1, y1, x2, y2]
        sx1, sy1, sx2, sy2 = slot_box
        slot_area = (sx2 - sx1) * (sy2 - sy1)
        
        for v_box in vehicle_boxes:
            vx1, vy1, vx2, vy2 = v_box
            
            # Calculate intersection coordinates
            ix1 = max(sx1, vx1)
            iy1 = max(sy1, vy1)
            ix2 = min(sx2, vx2)
            iy2 = min(sy2, vy2)
            
            if ix1 < ix2 and iy1 < iy2:
                intersection_area = (ix2 - ix1) * (iy2 - iy1)
                overlap_ratio = intersection_area / slot_area
                # If vehicle overlaps > 30% of the slot, mark occupied
                if overlap_ratio > 0.3:
                    return True
        return False

    def process_slots(self, frame, slots):
        # Get all vehicle bounding boxes in the frame
        vehicle_boxes = self.get_vehicle_boxes(frame)
        
        # Check each slot
        results = {}
        for slot_id, slot_box in slots.items():
            is_occupied = self.check_overlap(slot_box, vehicle_boxes)
            results[slot_id] = is_occupied
            
        return results, vehicle_boxes
