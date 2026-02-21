import cv2
import numpy as np
from keras.models import load_model
from collections import deque

# Load model
model = load_model('digit_recognition-master/digit_recognition/models/mnistCNN.h5')

# Buffer to stabilize predictions (stores last 10 frames)
prediction_history = deque(maxlen=10)

def get_number(y_pred):
    digit = np.argmax(y_pred)
    confidence = round(float(np.max(y_pred)) * 100, 2)
    return digit, confidence

def preprocess(img):
    h, w = img.shape
    if h == 0 or w == 0: return None

    # Resize to 20x20
    scale = 20.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to 28x28
    padded = np.zeros((28, 28), dtype=np.uint8)
    x_off, y_off = (28 - new_w) // 2, (28 - new_h) // 2
    padded[y_off:y_off+new_h, x_off:x_off+new_w] = img_resized

    # Normalize
    final = padded.astype('float32') / 255.0
    return final.reshape(1, 28, 28, 1)

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret: break

    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Blur to remove camera "grain" (fixes the 30% accuracy issue)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # 2. Use Otsu's Thresholding for a cleaner white-on-black mask
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Morphological Opening (removes tiny white specks/noise)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    current_digit = "?"
    current_conf = 0

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        # Higher area threshold (2500) prevents the AI from looking at dust/marks
        if cv2.contourArea(cnt) > 2500:
            x, y, w, h = cv2.boundingRect(cnt)
            roi = thresh[y:y+h, x:x+w]
            
            processed_input = preprocess(roi)
            if processed_input is not None:
                prediction = model.predict(processed_input, verbose=0)
                digit, confidence = get_number(prediction)
                
                # Add to history to stop "tumbling"
                prediction_history.append(digit)
                
                # Only update display if most frequent digit in buffer is consistent
                current_digit = max(set(prediction_history), key=prediction_history.count)
                current_conf = confidence

                # Color logic
                color = (0, 255, 0) if current_conf > 80 else (0, 0, 255)
                
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 3)
                cv2.putText(display, f"DIGIT: {current_digit} ({current_conf}%)", (x, y-15), 
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)

    cv2.imshow("Main Recognition", display)
    cv2.imshow("Cleaner AI View", thresh) # If this window is noisy, prediction fails

    if cv2.waitKey(1) == 27: break

video.release()
cv2.destroyAllWindows()