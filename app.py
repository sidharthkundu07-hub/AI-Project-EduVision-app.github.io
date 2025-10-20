# ==============================================================
# 🌍 AI Classroom Assistant (Streamlit Frontend)
# ==============================================================

import streamlit as st
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import spacy
from transformers import pipeline
import random
import tempfile

st.set_page_config(page_title="AI Classroom Assistant", layout="wide")

st.title("🤖 AI Classroom Assistant")
st.write("Real-time Engagement Detection + Lesson Summarization + AI Quiz Generator")

# -----------------------------
# Section 1: Lesson Input
# -----------------------------
st.header("1️⃣ Enter Lesson Text")
lesson_text = st.text_area("Paste your lesson here:", height=150)

# -----------------------------
# Section 2: Lesson Summarization
# -----------------------------
if st.button("Summarize Lesson"):
    summarizer = pipeline("summarization")
    summary = summarizer(lesson_text, max_length=60, min_length=25, do_sample=False)
    st.subheader("✏️ Lesson Summary")
    st.write(summary[0]['summary_text'])

# -----------------------------
# Section 3: Keyword Extraction
# -----------------------------
if st.button("Extract Keywords"):
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(lesson_text)
    keywords = [token.text for token in doc if token.pos_ in ['NOUN', 'VERB']]
    st.subheader("🧩 Keywords Detected")
    st.write(keywords)

# -----------------------------
# Section 4: AI Quiz Generator
# -----------------------------
if st.button("Generate AI Quiz"):
    try:
        quiz_questions = []
        question_templates = [
            "What is the role of {} in this topic?",
            "Explain how {} works?",
            "Why is {} important?",
            "Give an example of {} in real life.",
            "How does {} help in understanding the lesson?"
        ]
        for kw in random.sample(keywords, min(5, len(keywords))):
            quiz_questions.append(random.choice(question_templates).format(kw.capitalize()))
        st.subheader("❓ AI Generated Quiz")
        for i, q in enumerate(quiz_questions, 1):
            st.write(f"{i}. {q}")
    except:
        st.warning("Please extract keywords first!")

# -----------------------------
# Section 5: Webcam Engagement Detection
# -----------------------------
st.header("2️⃣ Webcam Engagement Detection")

st.write("Press Start to monitor engagement via webcam (eyes open/blink detection).")
if st.button("Start Webcam"):
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    blink_count = 0
    frame_count = 0
    engaged_frames = 0
    no_face_frames = 0

    stframe = st.empty()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            no_face_frames += 1
            status = "Not Engaged 😐 (No Face)"
            color = (0, 0, 255)
        else:
            no_face_frames = 0
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray)
                if len(eyes) >= 2:
                    engaged_frames += 1
                    status = "Engaged 😊"
                    color = (0, 255, 0)
                else:
                    blink_count += 1
                    engaged_frames += 1
                    status = "Blink Detected 😉"
                    color = (255, 255, 0)
        # Show frame in Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame, channels="RGB")
        
        # Exit if user closes notebook cell
        if frame_count > 300:  # 10 seconds approx
            break

    cap.release()
    st.success("✅ Webcam monitoring finished!")

    if frame_count > 0:
        engagement_percentage = (engaged_frames / frame_count) * 100
    else:
        engagement_percentage = 0
    st.write(f"**Total Frames:** {frame_count}")
    st.write(f"**Total Blinks Detected:** {blink_count}")
    st.write(f"**Engagement Percentage:** {engagement_percentage:.2f}%")

    # Plot engagement chart
    df = pd.DataFrame({
        "Frame": range(1, frame_count+1),
        "Engaged": [1]*engaged_frames + [0]*(frame_count-engaged_frames)
    })
    fig, ax = plt.subplots()
    ax.plot(df["Frame"], df["Engaged"], marker='o')
    ax.set_title("Student Engagement Over Time")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Engaged (1) / Not Engaged (0)")
    st.pyplot(fig)
