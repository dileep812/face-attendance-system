# Face Attendance & Analytics System

An enterprise-grade, GPU-accelerated **AI Face Attendance System** powered by **InsightFace SCRFD**, **ArcFace 512-D Deep Embeddings**, **Neon PostgreSQL (pgvector)**, and a **FastAPI Real-Time Web Analytics Dashboard**.

---

## 📐 System Architecture Overview

```mermaid
graph TD
    A["📷 Threaded Camera Stream (640x480)"] --> B["🖥️ Main UI Thread (60+ FPS Display)"]
    A --> C["⚡ GPU Worker Thread (NVIDIA RTX 3050)"]
    
    subgraph "AI Inference Pipeline"
        C --> D["1. SCRFD Face Detection & 5-Landmark Extraction"]
        D --> E["2. Face Quality & Sharpness Filter (Laplacian Variance)"]
        E --> F["3. Affine Face Alignment (112x112 Crop)"]
        F --> G["4. ArcFace 512-D Deep Feature Embedding Extraction"]
    end
    
    G --> H["🐘 Neon PostgreSQL (pgvector HNSW Vector Search)"]
    H -->|"Cosine Similarity Match"| I["📝 Attendance Log Recorded (5-Min Cooldown Protection)"]
    I --> B
    H --> J["📊 FastAPI Web Analytics Dashboard (http://localhost:8000)"]
```

---

## 🔍 How Face Detection, Landmark & Edge Extraction Works

### 1. Multi-Scale Face Detection (InsightFace SCRFD)
The system uses **SCRFD (Sample-Filtered Scale-Efficient Face Detector)** initialized on your **NVIDIA GeForce RTX 3050 Laptop GPU** (`DmlExecutionProvider`).
- **Input Resolution**: $640 \times 640$ pixels.
- **Feature Pyramid Network (FPN)**: Detects faces across multiple spatial scales, ensuring high recall for small, close, or partially occluded faces.
- **Bounding Boxes**: Outputs precise $[x_1, y_1, x_2, y_2]$ coordinates for every face detected in the frame.

### 2. Facial Landmark & Edge Tracking
For every detected face, SCRFD extracts **5 Key Facial Landmarks**:
- 👁️ Left Eye Center $(x_{le}, y_{le})$
- 👁️ Right Eye Center $(x_{re}, y_{re})$
- 👃 Nose Tip $(x_{n}, y_{n})$
- 👄 Left Mouth Corner $(x_{lm}, y_{lm})$
- 👄 Right Mouth Corner $(x_{rm}, y_{rm})$

### 3. Affine Face Alignment (Umeyama Algorithm)
Raw face crops are often tilted or rotated. The system applies a 2D Similarity Affine Transformation:
$$\mathbf{T} = \text{SimilarityTransform}(\mathbf{Landmarks}_{\text{live}}, \mathbf{Landmarks}_{\text{canonical}})$$
This normalizes the face into a standardized $112 \times 112$ RGB image crop, eliminating head tilt up to $25^\circ$.

### 4. Real-Time Quality & Sharpness Assessment
Before passing faces to the recognition network, the pipeline evaluates:
- **Distance & Size Filter**: Rejects bounding boxes smaller than $60 \times 60$ pixels.
- **Micro-Texture Sharpness Filter**: Computes the Laplacian Variance of the face crop:
  $$\text{Sharpness} = \text{Var}\big(\nabla^2 \text{Gray}\big) \ge 35.0$$
  Frames with motion blur or out-of-focus capture are filtered out automatically.
- **Pose Symmetry Check**: Verifies eye horizontal alignment ($|\text{eye}_{y1} - \text{eye}_{y2}| \le 25\text{px}$).

### 5. 512-Dimensional Deep Vector Extraction (ArcFace)
The aligned $112 \times 112$ face crop is passed to the **ArcFace (MobileFaceNet)** deep convolutional network:
- Extracts a **512-Dimensional Floating-Point Vector** representing unique facial features.
- Applies **$L_2$ Normalization**:
  $$\mathbf{v}_{\text{normalized}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$

---

## 👥 How Simultaneous Multi-Face Detection Works (2+ Faces)

When multiple people (e.g., **Dileep** and **Nagalakshmi**) stand in front of the camera simultaneously:

```text
Camera Frame (2 Faces Present)
  ├── Face #1 [x1,y1,x2,y2] ──> ArcFace 512-D Vector ──> Neon DB Match ──> Dileep (88% Match)
  └── Face #2 [x1,y1,x2,y2] ──> ArcFace 512-D Vector ──> Neon DB Match ──> Nagalakshmi (85% Match)
```

1. **Parallel Single-Pass Detection**:
   The GPU SCRFD model detects all bounding boxes $\{B_1, B_2, \dots, B_N\}$ in a single parallel inference pass.

2. **Simultaneous Server-Side Cosine Vector Search**:
   For each face $i$, the system executes a vector similarity query against Neon PostgreSQL using `pgvector`:
   $$\text{Cosine Similarity} = \mathbf{v}_{\text{live}} \cdot \mathbf{v}_{\text{db}} = 1 - \text{cosine\_distance}$$
   If $\text{Similarity} \ge 0.50$, the user is identified.

3. **Simultaneous Attendance Logging**:
   Both users are logged into the `attendance_logs` table in Neon DB at the **exact same timestamp** with a 5-minute cooldown guard.

4. **Multi-User Camera UI HUD**:
   - **Bounding Box Labels**: Displays `Dileep (88%)` and `Nagalakshmi (85%)` directly over their respective face bounding boxes.
   - **Pop-Up Cards Grid**: Displays separate Pop-Up Status Cards at the top of the camera screen, connected by pointer lines to each face.
   - **Stacked PIP Aligned Crops**: Displays aligned face thumbnails on the right side of the screen (`ALIGNED #1` and `ALIGNED #2`).

---

## ⚡ Multi-Threaded Asynchronous Engine

To achieve **60+ FPS butter-smooth camera rendering** on Windows:

- **Main UI Thread**:
  - Continuously grabs webcam frames at hardware speed.
  - Reads detection data under a thread-safe mutex (`threading.Lock()`).
  - Draws HUD elements and renders `cv2.imshow`.
- **Background Worker Thread**:
  - Runs continuous GPU inference on **NVIDIA GeForce RTX 3050 Laptop GPU**.
  - Performs InsightFace detection, feature extraction, and Neon DB database writes.

---

## 📊 Web Analytics Dashboard (FastAPI)

The project includes a full-stack **FastAPI Web Analytics Dashboard** (`server.py` & `static/index.html`):

- **4 KPI Metric Cards**: Total Enrolled Users, Today's Check-ins, Attendance Rate %, Average Confidence.
- **4 Interactive Charts (Chart.js)**:
  - 14-Day Attendance Trend Line Chart.
  - 24-Hour Peak Check-in Distribution Bar Chart.
  - Top Attendees Leaderboard.
  - Match Accuracy Doughnut Chart.
- **Enrolled Users Table**: Displays employee IDs, names, registration date, and total check-in counts.
- **Attendance Logs Table**: Real-time searchable check-in logs with color-coded confidence score badges and **📥 CSV Export**.

---

## 📁 Project Directory Structure

```
d:/PROJECTS/FACE ATTENDANCE/
├── main.py                # Main AI Entry Point (GPU Registration & Live Attendance)
├── server.py              # FastAPI Web Analytics Dashboard Server (Port 8000)
├── db_neon.py             # Neon PostgreSQL Database Module (pgvector)
├── camera_stream.py       # Threaded 0ms Latency Webcam Capture Engine
├── face_detector.py       # InsightFace SCRFD GPU Acceleration Wrapper
├── face_alignment.py      # 5-Point Landmark Affine Alignment Module
├── static/
│   └── index.html         # Dark-Mode Glassmorphism Analytics Web Dashboard UI
├── .env                   # Environment Variables (NEON_DATABASE_URL)
└── .venv/                 # Project Virtual Environment
```

---

## 🚀 How to Run the Project

### Prerequisites
- Python 3.10+
- NVIDIA GPU with DirectML (`onnxruntime-directml`)
- Neon PostgreSQL Database with `pgvector` extension

### 1. Run AI Face Attendance Pipeline
```powershell
.\.venv\Scripts\python.exe main.py
```
- Select `r` to register a new employee ID and name.
- Select `a` to run live multi-face attendance tracking.

### 2. Run Web Analytics Dashboard
```powershell
.\.venv\Scripts\python.exe server.py
```
Open your browser at **[http://localhost:8000](http://localhost:8000)**.
