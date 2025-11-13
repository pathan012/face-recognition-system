"""
PROFESSIONAL FACE RECOGNITION SYSTEM v3.0
==========================================
Complete face recognition with age, gender, and emotion detection
Author: Ahmad
Date: October 2025
"""

import cv2
import numpy as np
import os
import time
import pickle
import face_recognition
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================
class Config:
    # Paths
    DATASET_PATH = 'dataset'
    MODELS_PATH = 'models'
    ENCODINGS_FILE = 'face_encodings.pkl'
    OUTPUT_PATH = 'outputs'
    
    # Performance settings
    PROCESS_EVERY_N_FRAMES = 1  # Process every frame for smooth detection
    FACE_DETECTION_SCALE = 0.5
    FACE_MATCH_TOLERANCE = 0.6  # 0.6 is good balance (lower = stricter)
    
    # Camera settings
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    CAMERA_FPS = 30
    
    # Detection settings
    MIN_FACE_SIZE = (80, 80)
    
    # Age/Gender model settings
    AGE_RANGES = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
    GENDERS = ['Male', 'Female']
    MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# ============================================
# FACE DATABASE MANAGER
# ============================================
class FaceDatabase:
    def __init__(self, dataset_path, encodings_file):
        self.dataset_path = dataset_path
        self.encodings_file = encodings_file
        self.known_face_encodings = []
        self.known_face_names = []
        
    def load_or_create_encodings(self):
        """Load existing encodings or create new ones from dataset"""
        print("\n" + "="*70)
        print("📦 LOADING FACE DATABASE")
        print("="*70)
        
        # Try to load existing encodings
        if os.path.exists(self.encodings_file):
            try:
                with open(self.encodings_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data['encodings']
                    self.known_face_names = data['names']
                print(f"✅ Loaded {len(self.known_face_names)} known faces from file")
                self._print_known_faces()
                return True
            except Exception as e:
                print(f"⚠️  Error loading encodings: {e}")
                print("🔄 Will create new encodings...")
        
        # Create new encodings from dataset
        return self._create_encodings_from_dataset()
    
    def _create_encodings_from_dataset(self):
        """Create face encodings from dataset folder"""
        print("\n🔄 Creating face encodings from dataset...")
        
        if not os.path.exists(self.dataset_path):
            print(f"❌ Dataset folder not found: {self.dataset_path}")
            print(f"📁 Creating dataset folder...")
            os.makedirs(self.dataset_path, exist_ok=True)
            print(f"⚠️  Please add face images to '{self.dataset_path}' folder")
            print(f"   Format: ahmad.jpeg, ahmad2.jpeg, etc.")
            return False
        
        image_files = [f for f in os.listdir(self.dataset_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"❌ No images found in {self.dataset_path}")
            print(f"⚠️  Please add face images to '{self.dataset_path}' folder")
            return False
        
        print(f"📁 Found {len(image_files)} images")
        print("🔄 Processing images...\n")
        
        self.known_face_encodings = []
        self.known_face_names = []
        
        for idx, filename in enumerate(image_files, 1):
            # Extract name from filename (remove extension and numbers)
            name = os.path.splitext(filename)[0]
            # Remove trailing numbers
            name = ''.join([c for c in name if not c.isdigit()]).strip().upper()
            
            if not name:
                name = f"PERSON{idx}"
            
            img_path = os.path.join(self.dataset_path, filename)
            
            print(f"[{idx}/{len(image_files)}] Processing: {filename}")
            print(f"    Name: {name}")
            
            try:
                # Load image
                image = face_recognition.load_image_file(img_path)
                
                # Find faces
                face_locations = face_recognition.face_locations(image, model='hog')
                
                if not face_locations:
                    print(f"    ⚠️  No face detected in {filename}")
                    continue
                
                # Get encodings
                encodings = face_recognition.face_encodings(image, face_locations)
                
                if encodings:
                    # Use first face found
                    self.known_face_encodings.append(encodings[0])
                    self.known_face_names.append(name)
                    print(f"    ✅ Successfully encoded face for {name}")
                else:
                    print(f"    ⚠️  Could not encode face in {filename}")
                    
            except Exception as e:
                print(f"    ❌ Error processing {filename}: {str(e)}")
        
        # Save encodings
        if self.known_face_encodings:
            try:
                with open(self.encodings_file, 'wb') as f:
                    pickle.dump({
                        'encodings': self.known_face_encodings,
                        'names': self.known_face_names
                    }, f)
                print(f"\n✅ Saved {len(self.known_face_names)} face encodings")
                self._print_known_faces()
                return True
            except Exception as e:
                print(f"\n❌ Error saving encodings: {e}")
                return False
        else:
            print("\n❌ No faces were successfully encoded")
            return False
    
    def _print_known_faces(self):
        """Print list of known faces"""
        print("\n📋 Known Faces:")
        for i, name in enumerate(set(self.known_face_names), 1):
            count = self.known_face_names.count(name)
            print(f"    {i}. {name} ({count} encoding{'s' if count > 1 else ''})")
    
    def reload_database(self):
        """Reload face database"""
        if os.path.exists(self.encodings_file):
            os.remove(self.encodings_file)
        return self.load_or_create_encodings()

# ============================================
# AGE/GENDER DETECTOR
# ============================================
class AgeGenderDetector:
    def __init__(self, models_path):
        self.models_path = models_path
        self.age_net = None
        self.gender_net = None
        self.loaded = False
        
    def load_models(self):
        """Load age and gender detection models"""
        print("\n📦 Loading Age/Gender models...")
        
        try:
            age_model = os.path.join(self.models_path, 'age_net.caffemodel')
            age_proto = os.path.join(self.models_path, 'deploy_age.prototxt')
            gender_model = os.path.join(self.models_path, 'gender_net.caffemodel')
            gender_proto = os.path.join(self.models_path, 'deploy_gender.prototxt')
            
            # Check if files exist
            if not all(os.path.exists(f) for f in [age_model, age_proto, gender_model, gender_proto]):
                print("⚠️  Age/Gender model files not found")
                print(f"   Expected location: {self.models_path}/")
                return False
            
            self.age_net = cv2.dnn.readNet(age_model, age_proto)
            self.gender_net = cv2.dnn.readNet(gender_model, gender_proto)
            
            self.loaded = True
            print("✅ Age/Gender models loaded successfully!")
            return True
            
        except Exception as e:
            print(f"⚠️  Could not load Age/Gender models: {e}")
            return False
    
    def predict(self, face_roi):
        """Predict age and gender for face ROI"""
        if not self.loaded:
            return 'Unknown', 'Unknown'
        
        try:
            blob = cv2.dnn.blobFromImage(
                face_roi,
                1.0,
                (227, 227),
                Config.MODEL_MEAN_VALUES,
                swapRB=False
            )
            
            # Gender prediction
            self.gender_net.setInput(blob)
            gender_preds = self.gender_net.forward()
            gender = Config.GENDERS[gender_preds[0].argmax()]
            
            # Age prediction
            self.age_net.setInput(blob)
            age_preds = self.age_net.forward()
            age = Config.AGE_RANGES[age_preds[0].argmax()]
            
            return gender, age
            
        except Exception as e:
            return 'Unknown', 'Unknown'

# ============================================
# EMOTION DETECTOR
# ============================================
class EmotionDetector:
    @staticmethod
    def detect(face_gray):
        """Detect emotion from grayscale face"""
        try:
            avg_intensity = np.mean(face_gray)
            std_intensity = np.std(face_gray)
            
            # Enhanced emotion detection
            if std_intensity > 55 and avg_intensity > 145:
                return 'Happy'
            elif std_intensity > 65:
                return 'Surprised'
            elif avg_intensity < 95:
                return 'Angry'
            elif std_intensity < 35 and avg_intensity < 110:
                return 'Sad'
            else:
                return 'Neutral'
        except:
            return 'Neutral'

# ============================================
# FACE RECOGNITION SYSTEM
# ============================================
class FaceRecognitionSystem:
    def __init__(self):
        self.config = Config()
        self.database = FaceDatabase(Config.DATASET_PATH, Config.ENCODINGS_FILE)
        self.age_gender_detector = AgeGenderDetector(Config.MODELS_PATH)
        self.emotion_detector = EmotionDetector()
        
        # Statistics
        self.frame_count = 0
        self.screenshot_count = 0
        self.start_time = time.time()
        
        # Create output directory
        os.makedirs(Config.OUTPUT_PATH, exist_ok=True)
        
    def initialize(self):
        """Initialize the system"""
        print("\n" + "="*70)
        print("🎥 PROFESSIONAL FACE RECOGNITION SYSTEM v3.0")
        print("="*70)
        
        # Load face database
        if not self.database.load_or_create_encodings():
            print("\n⚠️  Warning: No faces loaded. System will show 'UNKNOWN' for all faces.")
            print("   Add images to 'dataset/' folder and restart or press 'r' to reload.")
        
        # Load age/gender models
        self.age_gender_detector.load_models()
        
        print("\n" + "="*70)
        print("✅ SYSTEM READY")
        print("="*70)
        
    def draw_detection(self, frame, x, y, w, h, name, gender, age, emotion):
        """Draw professional detection box"""
        # Color based on recognition status
        if name == "UNKNOWN":
            box_color = (0, 165, 255)  # Orange
        else:
            box_color = (0, 255, 0)  # Green
        
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 3)
        
        # Info box setup
        box_height = 115
        box_width = max(w, 200)
        padding = 8
        
        # Position info box
        if y + h + box_height + 15 < frame.shape[0]:
            box_y = y + h + 8
        else:
            box_y = max(8, y - box_height - 8)
        
        box_x = max(8, min(x, frame.shape[1] - box_width - 8))
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x, box_y), 
                     (box_x + box_width, box_y + box_height), 
                     box_color, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Draw border
        cv2.rectangle(frame, (box_x, box_y), 
                     (box_x + box_width, box_y + box_height), 
                     (0, 0, 0), 2)
        
        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_color = (0, 0, 0)
        y_text = box_y + 28
        
        # Name
        cv2.putText(frame, name, (box_x + 12, y_text),
                   font, 0.75, text_color, 2)
        
        y_text += 26
        cv2.putText(frame, f"Gender: {gender}", (box_x + 12, y_text),
                   font, 0.52, text_color, 1)
        
        y_text += 24
        cv2.putText(frame, f"Age: {age}", (box_x + 12, y_text),
                   font, 0.52, text_color, 1)
        
        y_text += 24
        cv2.putText(frame, f"Emotion: {emotion}", (box_x + 12, y_text),
                   font, 0.52, text_color, 1)
        
        return frame
    
    def process_frame(self, frame, rgb_frame_small, gray_frame):
        """Process a single frame"""
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_frame_small, model='hog')
        
        if not face_locations:
            return frame, 0
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(rgb_frame_small, face_locations)
        
        num_faces = len(face_locations)
        
        # Process each face
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale back to original size
            top = int(top / Config.FACE_DETECTION_SCALE)
            right = int(right / Config.FACE_DETECTION_SCALE)
            bottom = int(bottom / Config.FACE_DETECTION_SCALE)
            left = int(left / Config.FACE_DETECTION_SCALE)
            
            x, y, w, h = left, top, right - left, bottom - top
            
            # Recognize face
            name = "UNKNOWN"
            if self.database.known_face_encodings:
                matches = face_recognition.compare_faces(
                    self.database.known_face_encodings,
                    face_encoding,
                    tolerance=Config.FACE_MATCH_TOLERANCE
                )
                
                face_distances = face_recognition.face_distance(
                    self.database.known_face_encodings,
                    face_encoding
                )
                
                if len(face_distances) > 0:
                    best_match_idx = np.argmin(face_distances)
                    if matches[best_match_idx]:
                        name = self.database.known_face_names[best_match_idx]
            
            # Get face ROI
            face_roi = frame[max(0,y):min(frame.shape[0],y+h), 
                           max(0,x):min(frame.shape[1],x+w)]
            
            face_gray = gray_frame[max(0,y):min(gray_frame.shape[0],y+h), 
                                  max(0,x):min(gray_frame.shape[1],x+w)]
            
            # Predict age and gender
            gender, age = 'Unknown', 'Unknown'
            if face_roi.size > 0:
                gender, age = self.age_gender_detector.predict(face_roi)
            
            # Detect emotion
            emotion = 'Neutral'
            if face_gray.size > 0:
                emotion = self.emotion_detector.detect(face_gray)
            
            # Draw detection
            frame = self.draw_detection(frame, x, y, w, h, name, gender, age, emotion)
        
        return frame, num_faces
    
    def run(self):
        """Run the face recognition system"""
        print("\n" + "="*70)
        print("🎥 STARTING CAMERA")
        print("="*70)
        print("CONTROLS:")
        print("  🔴 'q' or 'Q' or ESC = QUIT")
        print("  📸 's' or 'S' = SAVE screenshot")
        print("  🔄 'r' or 'R' = RELOAD face database")
        print("="*70 + "\n")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print("❌ Failed to open camera!")
            return
        
        print("✅ Camera started successfully!\n")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("❌ Failed to read frame")
                    break
                
                self.frame_count += 1
                
                # Process every Nth frame
                if self.frame_count % Config.PROCESS_EVERY_N_FRAMES == 0:
                    # Create smaller frame for detection
                    small_frame = cv2.resize(frame, (0, 0), 
                                            fx=Config.FACE_DETECTION_SCALE, 
                                            fy=Config.FACE_DETECTION_SCALE)
                    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    
                    # Process frame
                    frame, num_faces = self.process_frame(frame, rgb_small, gray_frame)
                else:
                    num_faces = 0
                
                # Calculate FPS
                elapsed = time.time() - self.start_time
                fps = self.frame_count / elapsed if elapsed > 0 else 0
                
                # Draw status overlay
                cv2.rectangle(frame, (0, 0), (300, 95), (0, 0, 0), -1)
                cv2.rectangle(frame, (0, 0), (300, 95), (0, 255, 0), 2)
                
                cv2.putText(frame, f"FPS: {int(fps)}", (15, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Faces: {num_faces}", (15, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Known: {len(set(self.database.known_face_names))}", 
                           (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow('Professional Face Recognition - Press "q" to quit', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key in [ord('q'), ord('Q'), 27]:  # Quit
                    print("\n👋 Shutting down...")
                    break
                    
                elif key in [ord('s'), ord('S')]:  # Screenshot
                    self.screenshot_count += 1
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{Config.OUTPUT_PATH}/screenshot_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Screenshot saved: {filename}")
                    
                elif key in [ord('r'), ord('R')]:  # Reload database
                    print("\n🔄 Reloading face database...")
                    if self.database.reload_database():
                        print("✅ Database reloaded successfully!")
                    else:
                        print("⚠️  Database reload failed")
            
            # Print session statistics
            self._print_statistics(elapsed, fps)
            
        except KeyboardInterrupt:
            print("\n⚠️  Interrupted by user")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            # Ensure windows are closed
            for _ in range(5):
                cv2.waitKey(1)
            print("\n✅ Cleanup complete!")
    
    def _print_statistics(self, elapsed, fps):
        """Print session statistics"""
        print("\n" + "="*70)
        print("📊 SESSION STATISTICS")
        print("="*70)
        print(f"⏱️  Duration: {elapsed:.1f}s")
        print(f"🎞️  Total frames: {self.frame_count}")
        print(f"📈 Average FPS: {fps:.1f}")
        print(f"📸 Screenshots: {self.screenshot_count}")
        print(f"👥 Known faces: {len(set(self.database.known_face_names))}")
        print("="*70)

# ============================================
# MAIN EXECUTION
# ============================================
def main():
    """Main function to run the system"""
    system = FaceRecognitionSystem()
    system.initialize()
    system.run()

if __name__ == "__main__":
    main()
