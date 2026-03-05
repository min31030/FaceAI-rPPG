import os
import numpy as np
import pandas as pd
from main import load_model, load_state, crop_face, get_hr
import cv2

# --- CONFIGURATION: NOW LOOKING AT BOTH FOLDERS ---
DATASET_PATHS = [
    "/root/data/DATASET_1/DATASET_1",
    "/root/data/DATASET_2/DATASET_2"
]
MODEL_PATH = "model.onnx"
STATE_PATH = "state.json"

def get_ground_truth(folder_path):
    # Subject 10 uses gtdump.xmp; others use ground_truth.txt
    for filename in ["gtdump.xmp", "ground_truth.txt"]:
        gt_file = os.path.join(folder_path, filename)
        if os.path.exists(gt_file):
            try:
                # Column 1 (index 1) is usually the HR in BPM
                data = np.loadtxt(gt_file, delimiter=',', usecols=1)
                return np.mean(data)
            except: continue
    return None

results = []
predict = load_model(MODEL_PATH)
state = load_state(STATE_PATH)

print(f"{'Subject':<12} | {'Predicted':<10} | {'Actual':<10} | {'Error (MAE)':<10}")
print("-" * 60)

for base_path in DATASET_PATHS:
    if not os.path.exists(base_path): continue
    
    for subject_folder in sorted(os.listdir(base_path)):
        full_path = os.path.join(base_path, subject_folder)
        video_file = os.path.join(full_path, "vid.avi")
        
        if os.path.isdir(full_path) and os.path.exists(video_file):
            cap = cv2.VideoCapture(video_file)
            signals = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                cropped = crop_face(frame)
                bvp, state = predict(cropped, state)
                signals.append(bvp)
            cap.release()
            
            if signals:
                pred_hr = get_hr(np.array(signals), hr_min=45) 
                actual_hr = get_ground_truth(full_path)
                
                if actual_hr:
                    error = abs(pred_hr - actual_hr)
                    print(f"{subject_folder:<12} | {pred_hr:<10.2f} | {actual_hr:<10.2f} | {error:<10.2f}")
                    results.append(error)

# --- FINAL SUMMARY ---
if results:
    print("-" * 60)
    print(f"FINAL BASELINE MAE (Average of {len(results)} Subjects): {np.mean(results):.2f} BPM")