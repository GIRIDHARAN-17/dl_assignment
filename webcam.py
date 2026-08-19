import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("real_time_object_cnn.keras")
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Cannot read frame.")
        break

    image = cv2.resize(frame, (32, 32))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    pred = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    cls = int(np.argmax(pred))
    conf = pred[cls] * 100

    cv2.putText(frame, f"{class_names[cls]}: {conf:.2f}%", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imshow("Real-Time Object Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
