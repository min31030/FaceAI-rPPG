import mediapipe as mp
import cv2, json
import onnxruntime as ort
import numpy as np
from scipy.signal import welch

import os
os.environ['vblank_mode'] = '0' # Disables GPU sync
os.environ['GALLIUM_DRIVER'] = 'softpipe' # Forces CPU rendering
def crop_face(frame):
    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, 
        static_image_mode=True, 
        min_detection_confidence=0.5) as fm:
        
        results = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Safety Check: If no face is found, return a blank 36x36 image 
        # to prevent the script from crashing.
        if not results.multi_face_landmarks:
            return np.zeros((36, 36, 3), dtype='float32')

        landmarks = results.multi_face_landmarks[0].landmark
        xaxis = [i.x for i in landmarks if i.x > 0]
        yaxis = [i.y for i in landmarks if i.y > 0]

        xmin, xmax = min(xaxis) * frame.shape[1], max(xaxis) * frame.shape[1]
        ymin, ymax = min(yaxis) * frame.shape[0], max(yaxis) * frame.shape[0]

        img = frame[round(ymin):round(ymax), round(xmin):round(xmax), ::-1].astype('float32') / 255
        return cv2.resize(img, (36, 36), interpolation=cv2.INTER_AREA)
def load_state(path):
    with open(path, 'r') as f:
        return json.load(f)
     
def load_model(path):
    model = ort.InferenceSession(path)
    def run(img, state, dt=1/30):
        result = model.run(None, {"arg_0.1": img[None, None], "onnx::Mul_37": [dt], **state})
        bvp, new_state = result[0][0, 0], result[1:]
        return bvp, dict(zip(state, new_state))
    return run

def get_hr(y, sr=30, hr_min=45, hr_max=150):
    p, q = welch(y, sr, nfft=int(1e5 / sr), nperseg=np.min((len(y) - 1, 256)))
    return p[(p > hr_min / 60) & (p < hr_max / 60)][np.argmax(
        q[(p > hr_min / 60) & (p < hr_max / 60)])] * 60

# --- Add this at the bottom of your main.py ---
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', type=str, required=True)
    args = parser.parse_args()

    # 1. Load the video
    cap = cv2.VideoCapture(args.video_path)
    bvp_signals = []
    
    # 2. Setup model and state
    predict = load_model("model.onnx")
    state = load_state("state.json")

    print("Processing video frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Crop face and run model
        cropped = crop_face(frame)
        bvp, state = predict(cropped, state)
        bvp_signals.append(bvp)

    cap.release()

    # 3. Calculate and Print HR
    if bvp_signals:
        final_hr = get_hr(np.array(bvp_signals))
        print(f"\nSUCCESS! Predicted Heart Rate: {final_hr:.2f} BPM")
    else:
        print("Error: No frames processed.")