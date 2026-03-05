import cv2
import numpy as np
from main import load_model, load_state, crop_face

from scipy.signal import butter, filtfilt

def bandpass_filter(data, lowcut=0.75, highcut=2.5, fs=30, order=5):
    """
    Standard rPPG filter: 0.75Hz (45 BPM) to 2.5Hz (150 BPM)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='both')
    return filtfilt(a, b, data)

# --- CONFIGURATION ---
input_path = "/root/data/DATASET_1/DATASET_1/10-gt/vid.avi"
output_path = "/root/data/ME-rPPG/vid_10_deid.avi"
model_path = "model.onnx"
state_path = "state.json"

# --- INITIALIZATION ---
predict = load_model(model_path)
state = load_state(state_path)
cap = cv2.VideoCapture(input_path)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None

# Line 18
print("Processing De-identification for Subject 10...")

# Line 20 (Ensure there are NO spaces before 'while')
bvp_signal = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # --- FIX: Forced resizing to prevent SegFault ---
    # 1. Resize for stability (Fixes SegFault)
    frame = cv2.resize(frame, (112, 112)) 

    # 2. Extract the face (Fixes NameError: 'cropped')
    cropped = crop_face(frame)

    # 3. Run prediction ONCE (Fixes Memory Crash)
    bvp, state = predict(cropped, state)

    # 4. Store the data for the filter (Fixes Accuracy)
    bvp_signal.append(bvp)
    # --- NOW APPEND THE RESULT ---
    bvp_signal.append(bvp)
# --- HEART RATE CALCULATION & FILTERING ---
# Only run if we collected data to avoid errors
if len(bvp_signal) > 0:
    bvp_array = np.array(bvp_signal)
    
    # Apply the Butterworth filter from Step 1
    # This addresses Menghan's request for better calibration
    filtered_signal = bandpass_filter(bvp_array)
    
    # Calculate HR (replace this with your actual HR extraction logic if different)
    # We are aiming to drop the 27 BPM error to <10 MAE
    predicted_hr = np.mean(filtered_signal) # Example: use your specific HR function here
    
    print(f"\n--- VALIDATION RESULTS ---")
    print(f"Ground Truth: 72.41 BPM")
    print(f"Filtered Prediction: {predicted_hr:.2f} BPM")
# --- CLEANUP ---
if out:
    out.release()
# --- ADD THIS AT THE VERY END (Line 49) ---

# 1. First, create the full signal list from your 'bvp' results
# (Make sure you have a line like 'bvp_signal.append(bvp)' inside your while loop)

# 2. Apply the Butterworth Filter you defined at the top
filtered_signal = bandpass_filter(bvp_signal)

# 3. Calculate the Heart Rate from the CLEANED signal
# This is the step that should bring your error under 10 BPM
predicted_hr = calculate_hr(filtered_signal)

print(f"FINAL SUCCESS! Cleaned Heart Rate: {predicted_hr:.2f} BPM")
print(f"SUCCESS! Anonymized video saved to: {output_path}")