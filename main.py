import cv2
import numpy as np
import tensorflow as tf

#Eğitilmiş modeli yüklüyoruz
model = tf.keras.models.load_model("face_model.h5")


class_names = ["meryem", "ebru"]  

# bizi doğru tanıyor mu diye kontrol ediyoruz
cap = cv2.VideoCapture(0)
img_height, img_width = 224, 224

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # işlemm
    img = cv2.resize(frame, (img_height, img_width))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # tahmin
    predictions = model.predict(img)
    class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])

    label = f"{class_names[class_idx]} ({confidence:.2f})"
    cv2.putText(frame, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Kamera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
