import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Load mô hình đã train
model = load_model("rafdb_emotion_model.h5")

# Mapping nhãn cảm xúc
emotion_labels = {
    0: "Surprise",
    1: "Fear",
    2: "Disgust",
    3: "Happy",
    4: "Sad",
    5: "Angry",
    6: "Neutral"
}

# Hàm dự đoán cảm xúc từ ảnh
def predict_emotion(face_img):
    face_resized = cv2.resize(face_img, (96, 96))
    face_array = face_resized.astype("float32") / 255.0
    face_array = np.expand_dims(face_array, axis=0)
    pred = model.predict(face_array)
    return emotion_labels[np.argmax(pred)]

# Xử lý ảnh dùng Matplotlib
def process_image():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    img = cv2.imread(file_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        messagebox.showinfo("Thông báo", "Không tìm thấy gương mặt")
        return

    plt.figure(figsize=(10, 8))
    plt.imshow(img_rgb)
    ax = plt.gca()

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        emotion = predict_emotion(face)

        # Vẽ khung và tên cảm xúc bên dưới
        ax.add_patch(plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='green', facecolor='none'))
        plt.text(x, y+h+15, emotion, color='blue', fontsize=12)

    plt.axis("off")
    plt.title("Chuẩn đoán cảm xúc từ ảnh")
    plt.show()

# Xử lý camera (dùng OpenCV)
def process_camera():
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            emotion = predict_emotion(face)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, emotion, (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        cv2.imshow("Camera - Nhận diện cảm xúc", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Giao diện Tkinter
root = tk.Tk()
root.title("Chẩn đoán cảm xúc từ khuôn mặt")
root.geometry("400x200")

label = tk.Label(root, text="Chọn phương thức chẩn đoán:", font=("Arial", 14))
label.pack(pady=20)

btn_image = tk.Button(root, text="🖼️ Chọn ảnh để chuẩn đoán", command=process_image, width=30)
btn_image.pack(pady=10)

btn_camera = tk.Button(root, text="📷 Mở camera", command=process_camera, width=30)
btn_camera.pack(pady=10)

root.mainloop()
