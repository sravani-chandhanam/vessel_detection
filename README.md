**🚢 Vessel Detection System using YOLOv8-OBB**

**📌 Project Overview**

The Vessel Detection System is an AI-based application that detects ships in satellite images using the YOLOv8-OBB (Oriented Bounding Box) model.
This system allows users to upload satellite images, processes them using deep learning, and displays detected vessels with annotated bounding boxes.

**🎯 Objectives**

Detect vessels in satellite imagery accurately

Use oriented bounding boxes (OBB) for better detection of rotated ships

Provide an easy-to-use web interface

Integrate AIS (Automatic Identification System) data for enhanced analysis


**🏗️ System Architecture**

The system consists of the following components:

Frontend (Web UI) – Upload and display results

Backend Server – Handles processing and model execution

YOLOv8-OBB Model – Detects vessels

Image Storage – Stores uploaded images

AIS Data Module – Stores ship-related information


**🔄 Workflow**

1. User uploads a satellite image


2. Image is validated and preprocessed


3. YOLOv8-OBB model detects vessels


4. Detection results are generated


5. Annotated image is created


6. Results are displayed to the user

**⚙️ Technologies Used**

Python

YOLOv8 (Ultralytics)

OpenCV

Flask / FastAPI (Backend)

HTML, CSS, JavaScript (Frontend)

NumPy, Pandas


**📂 Project Structure**

Vessel-Detection-System/
│── dataset/
│── models/
│── backend/
│   │── app.py
│   │── preprocessing.py
│   │── detection.py
│── frontend/
│   │── index.html
│   │── styles.css
│── outputs/
│── requirements.txt
│── README.md


**🚀 Installation**

1️⃣ Clone the Repository

git clone https://github.com/your-username/vessel-detection-system.git
cd vessel-detection-system

2️⃣ Install Dependencies

pip install -r requirements.txt

3️⃣ Run the Application

python app.py

4️⃣ Open in Browser

http://localhost:5000



**🧠 Model Details**

Model: YOLOv8-OBB

Task: Object Detection with rotation

Input: Satellite Images

**Output:**

Vessel locations

Oriented bounding boxes

Confidence scores

📊 Features

Upload satellite images

Detect vessels with high accuracy

Annotated output images

AIS data integration

User-friendly interface

📸 Sample Output

Annotated satellite image with detected ships

Bounding boxes aligned with vessel orientation

🔍 Applications

Maritime surveillance

Defense and security

Port monitoring

Illegal fishing detection

Shipping route analysis


🚧 Future Enhancements

Real-time satellite data integration

Live vessel tracking

Mobile application support

Improved model accuracy

Cloud deployment


🤝 Contributing

Contributions are welcome!
Feel free to fork this repository and submit a pull request.


📜 License

This project is licensed under the MIT License.


👩‍💻 Author

**SRAVANI CHANDHANAM**


If you want, I can also create: ✅ Short README (for college submission)
✅ PPT content for presentation
✅ GitHub description + tags
