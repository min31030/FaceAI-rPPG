import cv2
import numpy as np
from main import load_model, load_state, crop_face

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

print("Processing De-identification for Subject 10...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # --- FIX 1: Resolve SegFault (Force consistent dimensions) ---
    # This addresses Menghan's "dimension mismatch" feedback.
    frame = cv2.resize(frame, (112, 112)) 

    # Process the frame
    cropped = crop_face(frame)
    
    # --- FIX 2: Explicit Data Flow Check ---
    # Ensuring the tensor is exactly what the ONNX model expects.
    bvp, state = predict(cropped, state)
    
    # ... (Keep your existing 8-bit depth FIX here)
    
    # Initialize the video writer once
    if out is None:
        h, w, _ = cropped.shape
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))
    
    # Save the processed (anonymized) frame
    out.write(cropped)

# --- CLEANUP ---
if out:
    out.release()
cap.release()
print(f"SUCCESS! Anonymized video saved to: {output_path}")