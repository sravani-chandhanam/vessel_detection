import streamlit as st
from ultralytics import YOLO
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
import tempfile
import os

st.set_page_config(page_title="Advanced Offline Vessel Detection System", layout="wide")

st.title("🚢 Advanced Offline Vessel Detection System")
st.write("AI-Powered Maritime Surveillance (Fully Offline)")

model = YOLO("yolov8n.pt")

conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.4, 0.05)

mode = st.radio("Select Mode:", ["Image Detection", "Video Detection"])

# ---------------- IMAGE DETECTION ---------------- #

if mode == "Image Detection":

    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image = np.array(image)

        st.image(image, caption="Original Image", channels="RGB")

        results = model.predict(image, conf=conf_threshold)
        annotated_image = image.copy()

        total_ships = 0
        small_ships = 0
        medium_ships = 0
        large_ships = 0
        confidences = []

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]

            if class_name == "boat":
                total_ships += 1
                confidences.append(conf)

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1
                area = width * height

                if area < 5000:
                    size_label = "Small Ship"
                    small_ships += 1
                elif area < 20000:
                    size_label = "Medium Ship"
                    medium_ships += 1
                else:
                    size_label = "Large Ship"
                    large_ships += 1

                label = f"{size_label} ({conf:.2f})"

                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated_image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        st.image(annotated_image, caption="Detected Image", channels="RGB")

        # -------- Analytics -------- #

        st.subheader("📊 Detection Analytics")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Ships", total_ships)
        col2.metric("Small Ships", small_ships)
        col3.metric("Medium Ships", medium_ships)
        col4.metric("Large Ships", large_ships)

        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            st.metric("Average Confidence", f"{avg_conf:.2f}")
        else:
            avg_conf = 0

        # -------- Confidence Chart -------- #

        if confidences:
            st.subheader("📈 Detection Confidence Chart")

            plt.figure()
            plt.bar(range(len(confidences)), confidences)
            plt.xlabel("Detection Index")
            plt.ylabel("Confidence Score")
            plt.title("Confidence Scores of Detected Ships")
            st.pyplot(plt)

        # -------- Size Distribution Chart -------- #

        st.subheader("📊 Ship Size Distribution")

        labels = ["Small", "Medium", "Large"]
        sizes = [small_ships, medium_ships, large_ships]

        plt.figure()
        plt.bar(labels, sizes)
        plt.xlabel("Ship Size")
        plt.ylabel("Count")
        plt.title("Ship Size Distribution")
        st.pyplot(plt)

        # -------- PDF Report -------- #

        if st.button("📥 Download Report as PDF"):

            file_path = "Vessel_Detection_Report.pdf"
            doc = SimpleDocTemplate(file_path, pagesize=letter)
            elements = []
            styles = getSampleStyleSheet()

            elements.append(Paragraph("Maritime Surveillance Report", styles["Title"]))
            elements.append(Spacer(1, 0.5 * inch))

            report_text = f"""
            Total Ships Detected: {total_ships}<br/>
            Small Ships: {small_ships}<br/>
            Medium Ships: {medium_ships}<br/>
            Large Ships: {large_ships}<br/>
            Average Confidence: {round(avg_conf,2)}<br/>
            """

            elements.append(Paragraph(report_text, styles["Normal"]))
            doc.build(elements)

            with open(file_path, "rb") as f:
                st.download_button(
                    label="Download PDF",
                    data=f,
                    file_name="Vessel_Detection_Report.pdf",
                    mime="application/pdf"
                )

# ---------------- VIDEO DETECTION ---------------- #

if mode == "Video Detection":

    uploaded_video = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"])

    if uploaded_video is not None:

        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=conf_threshold)

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]

                if class_name == "boat":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        "Ship",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            stframe.image(frame, channels="BGR")

        cap.release()
        os.unlink(tfile.name)
