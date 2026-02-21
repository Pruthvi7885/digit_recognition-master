'''import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your model
model = load_model("emnist_letters_CNN.h5")

# EMNIST 'Letters' dataset: 1=A, 2=B ... 26=Z. 
# We put a space or '-' at index 0 because EMNIST doesn't use 0 for letters.
alphabet = "-ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def preprocess(img):
    # 1. Standardize size to 20x20 inside a 28x28 white-on-black field
    h, w = img.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 2. Pad to 28x28
    padded = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    padded[y_off:y_off+new_h, x_off:x_off+new_w] = img

    # 3. EMNIST CRITICAL STEP: Transpose (Flip and Rotate)
    # Most EMNIST models are trained on transposed images.
    # If the output is still wrong, try: return cv2.rotate(padded, cv2.ROTATE_90_CLOCKWISE)
    processed = cv2.transpose(padded)
    
    # 4. Normalize
    processed = processed.astype("float32") / 255.0
    processed = np.expand_dims(processed, axis=(0, -1)) 
    
    return processed, padded # Returning 'padded' for debugging view

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret: break

    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Thresholding to get white letter on black background
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 5
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Get the largest object
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 1500:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Crop and Preprocess
            roi = thresh[y:y+h, x:x+w]
            processed_input, debug_img = preprocess(roi)

            # Predict
            prediction = model.predict(processed_input, verbose=0)
            idx = np.argmax(prediction)
            conf = np.max(prediction) * 100

            # MAP TO LETTER
            # Safety check: if idx is within our alphabet string length
            if idx < len(alphabet):
                char = alphabet[idx]
            else:
                char = "?"

            # DISPLAY LOGIC
            color = (0, 255, 0) if conf > 60 else (0, 0, 255)
            
            # Draw bounding box and label
            cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
            # Big text for the letter
            cv2.putText(display, f"LETTER: {char}", (x, y-40), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
            cv2.putText(display, f"CONF: {conf:.1f}%", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

            # DEBUG: Show what the AI sees in the top-left corner
            debug_resized = cv2.resize(debug_img, (100, 100))
            display[0:100, 0:100] = cv2.cvtColor(debug_resized, cv2.COLOR_GRAY2BGR)
            cv2.putText(display, "AI VIEW", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    cv2.imshow("EMNIST Recognition", display)
    if cv2.waitKey(1) == 27: break

video.release()
cv2.destroyAllWindows()'''
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("emnist_letters_CNN.h5")

# We create two mapping options. Most EMNIST models use 0-25 or 1-26.
# If index 0 shows '?', we shift it.
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def preprocess(img):
    # 1. Resize and Pad
    h, w = img.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    padded[y_off:y_off+new_h, x_off:x_off+new_w] = img

    # 2. EMNIST Transpose (Crucial for A, V, U recognition)
    processed = cv2.transpose(padded)
    
    # 3. Normalize
    processed = processed.astype("float32") / 255.0
    processed = np.expand_dims(processed, axis=(0, -1)) 
    
    return processed

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret: break

    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Use Median Blur to preserve edges (better for 'V' vs 'U')
    blurred = cv2.medianBlur(gray, 5)
    
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 4)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 1500:
            x, y, w, h = cv2.boundingRect(cnt)
            roi = thresh[y:y+h, x:x+w]
            
            processed_input = preprocess(roi)
            prediction = model.predict(processed_input, verbose=0)
            idx = np.argmax(prediction)
            conf = np.max(prediction) * 100

            # --- DYNAMIC MAPPING FIX ---
            # If your model predicts 0 for A, use alphabet[idx]
            # If your model predicts 1 for A, use alphabet[idx-1]
            try:
                # Adjusting for 1-based indexing (EMNIST default)
                if idx == 0:
                    char_name = "A" # If 0 is being predicted for A
                else:
                    char_name = alphabet[idx - 1] 
            except:
                char_name = "?"

            # Confidence threshold to change color
            color = (0, 255, 0) if conf > 75 else (0, 0, 255)

            # Draw UI
            cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
            cv2.putText(display, f"LETTER: {char_name}", (x, y-15), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
            cv2.putText(display, f"{conf:.1f}%", (x, y+h+25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("EMNIST Recognition", display)
    if cv2.waitKey(1) == 27: break

video.release()
cv2.destroyAllWindows()