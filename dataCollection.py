import cv2
import numpy as np
import os

# -------------------- Configuration --------------------
directory = 'dataSet'
minValue = 70
labels = ['0'] + [chr(i) for i in range(65, 91)]  # 0 + A-Z

# Create folders if they don't exist
for label in labels:
    os.makedirs(os.path.join(directory, label), exist_ok=True)

# -------------------- Camera Setup --------------------
capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not capture.isOpened():
    raise Exception("Cannot open camera. Make sure it is connected and not used by another app.")

# -------------------- Main Loop --------------------
while True:
    ret, frame = capture.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # Count existing images for each label
    count = {label: len(os.listdir(os.path.join(directory, label))) for label in labels}

    # Display counts on screen
    y_pos = 20
    for label in labels:
        cv2.putText(frame, f"{label} : {count[label]}", (10, y_pos), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 1)
        y_pos += 20

    # Define ROI coordinates
    x1 = int(0.5 * frame.shape[1])
    y1 = 10
    x2 = frame.shape[1] - 10
    y2 = int(0.5 * frame.shape[1])

    # Draw ROI rectangle
    cv2.rectangle(frame, (x1-1, y1-1), (x2+1, y2+1), (255, 0, 0), 1)

    # Extract ROI
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 2)
    th3 = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 11, 2)
    _, test_image = cv2.threshold(th3, minValue, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    test_image = cv2.resize(test_image, (300, 300))

    # Show frames
    cv2.imshow("Frame", frame)
    cv2.imshow("ROI", test_image)

    # Keyboard input for data collection
    key = cv2.waitKey(10) & 0xFF
    if key == 27:  # ESC to exit
        break
    for label in labels:
        if key == ord(label.lower()) or key == ord(label):
            img_path = os.path.join(directory, label, f"{count[label]}.jpg")
            cv2.imwrite(img_path, test_image)
            print(f"Saved {img_path}")

# Release resources
capture.release()
cv2.destroyAllWindows()
