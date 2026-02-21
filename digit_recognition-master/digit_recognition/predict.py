import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load PROFESSIONAL trained model
model = load_model('digit_recognition-master/digit_recognition/models/emnist_letters_CNN.h5')

# Alphabet mapping
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# PROFESSIONAL EMNIST preprocessing function
def preprocess(img):

    # Convert to clean binary
    img = cv2.bitwise_not(img)

    img = cv2.GaussianBlur(img, (5,5), 0)

    _, img = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Resize while keeping aspect ratio
    h, w = img.shape

    scale = 20.0 / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img = cv2.resize(img, (new_w, new_h))

    # Create blank image
    padded = np.zeros((28,28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    padded[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = img

    # CENTER using center of mass
    coords = np.column_stack(np.where(padded > 0))

    if coords.shape[0] > 0:

        center = coords.mean(axis=0).astype(int)

        shiftx = 14 - center[1]
        shifty = 14 - center[0]

        M = np.float32([
            [1, 0, shiftx],
            [0, 1, shifty]
        ])

        padded = cv2.warpAffine(padded, M, (28,28))

    # Fix EMNIST orientation
    padded = np.rot90(padded)
    padded = np.fliplr(padded)

    # Normalize
    padded = padded.astype("float32") / 255.0

    padded = padded.reshape(1,28,28,1)

    return padded


# Start camera
video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Camera not detected")
    exit()


while True:

    ret, frame = video.read()

    if not ret:
        break

    display = frame.copy()
    contour_frame = frame.copy()

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Noise removal
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # OTSU threshold
    _, thresh = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Strengthen strokes
    kernel = np.ones((3,3), np.uint8)

    dilated = cv2.dilate(thresh, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    predicted_letter = ""
    confidence = 0

    if len(contours) > 0:

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        for contour in contours:

            if cv2.contourArea(contour) > 1500:

                x, y, w, h = cv2.boundingRect(contour)

                # Draw rectangle
                cv2.rectangle(
                    display,
                    (x,y),
                    (x+w,y+h),
                    (255,0,255),
                    2
                )

                # Draw contour
                cv2.drawContours(
                    contour_frame,
                    [contour],
                    -1,
                    (0,255,0),
                    2
                )

                # Extract letter
                letter_img = dilated[y:y+h, x:x+w]

                # Preprocess
                processed = preprocess(letter_img)

                # Predict
                prediction = model.predict(processed, verbose=0)

                index = np.argmax(prediction)

                predicted_letter = alphabet[index]

                confidence = np.max(prediction) * 100

                break

    # Display prediction
    if predicted_letter != "":

        text = f"Letter: {predicted_letter} ({confidence:.1f}%)"

        cv2.putText(
            display,
            text,
            (30,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

    # Show windows
    cv2.imshow("Live Camera", frame)
    cv2.imshow("Threshold Frame", thresh)
    cv2.imshow("Contour Frame", contour_frame)
    cv2.imshow("Prediction Frame", display)

    key = cv2.waitKey(1)

    if key == 27:
        break


video.release()
cv2.destroyAllWindows()
