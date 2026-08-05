import cv2
import numpy as np
import time
import threading
import onnxruntime as ort
from insightface.app import FaceAnalysis
from db_neon import NeonAttendanceDB
from face_alignment import align_face
from camera_stream import ThreadedWebcam

# ==========================================
# CONFIGURATION
# ==========================================
MATCH_THRESHOLD = 0.50             # ArcFace cosine similarity threshold
MIN_FACE_SIZE = 60                 # Minimum face width/height in pixels
MIN_SHARPNESS_SCORE = 35.0         # Minimum Laplacian variance for blur filter
COOLDOWN_SECONDS = 300            # 5-minute cooldown between duplicate logs

def get_gpu_onnx_providers():
    """Detects available GPU hardware providers, strictly targeting NVIDIA GeForce RTX 3050 Laptop GPU (Device 1)."""
    available = ort.get_available_providers()
    providers = []
    
    # Strictly target GPU 1 (NVIDIA GeForce RTX 3050 Laptop GPU)
    if 'DmlExecutionProvider' in available:
        providers.append(('DmlExecutionProvider', {'device_id': 1}))
    if 'CUDAExecutionProvider' in available:
        providers.append(('CUDAExecutionProvider', {
            'device_id': 0,
            'arena_extend_strategy': 'kNextPowerOfTwo',
            'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
            'cudnn_conv_algo_search': 'EXHAUSTIVE',
            'do_copy_in_default_stream': True,
        }))
    return providers

def assess_face_quality(frame, face):
    """
    Evaluates face quality before recognition:
    1. Size Check: Filters small, distant faces (< 60px).
    2. Blur/Sharpness Check: Filters blurry frames via Laplacian variance.
    3. Head Pose Symmetry: Ensures face is facing relatively forward.
    """
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = max(0, bbox[0]), max(0, bbox[1]), min(frame.shape[1], bbox[2]), min(frame.shape[0], bbox[3])
    
    w, h = x2 - x1, y2 - y1
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False, f"Face Too Far / Small ({w}x{h}px)"

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False, "Invalid Crop"

    # Laplacian variance check for image sharpness
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < MIN_SHARPNESS_SCORE:
        return False, f"Blurry Frame ({sharpness:.1f})"

    # Eye level landmark alignment check (prevents extreme tilt)
    if face.kps is not None and len(face.kps) >= 2:
        left_eye, right_eye = face.kps[0], face.kps[1]
        eye_angle = abs(left_eye[1] - right_eye[1])
        if eye_angle > 25:
            return False, "Extreme Head Tilt"

    return True, "High Quality"

def render_camera_hud_and_popups(frame, active_faces):
    """
    Renders camera alignment guide, face corner brackets, detection pointer lines,
    pop-up status cards, and top-right aligned face PIP preview.
    """
    h, w, _ = frame.shape

    # 1. Draw subtle Face Alignment Guide Oval in Camera Center
    center_x, center_y = w // 2, int(h * 0.45)
    axes_w, axes_h = int(w * 0.18), int(h * 0.28)
    
    # Draw central alignment guide
    cv2.ellipse(frame, (center_x, center_y), (axes_w, axes_h), 0, 0, 360, (160, 160, 160), 1, cv2.LINE_AA)
    if len(active_faces) == 0:
        cv2.putText(frame, "ALIGN FACE HERE", (center_x - 70, center_y + axes_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # 2. Process Detections and Render Connecting Lines & Pop-Up Banners
    for i, face_data in enumerate(active_faces):
        x1, y1, x2, y2 = face_data['bbox']
        landmarks = face_data['landmarks']
        quality_valid = face_data.get('quality_valid', True)
        matched = face_data.get('matched', False)
        name = face_data.get('name', 'Unknown')
        similarity_pct = int(face_data.get('similarity', 0.0) * 100)

        if not quality_valid:
            theme_color = (0, 165, 255)   # Orange for quality alert
            status_header = "QUALITY WARNING"
            status_msg = f"{name}"
        elif matched:
            theme_color = (0, 255, 0)     # Green for verified match
            status_header = "FACE MATCHED"
            status_msg = f"{name} ({similarity_pct}% Match)"
        else:
            theme_color = (0, 0, 255)     # Red for unrecognized face
            status_header = "UNKNOWN FACE"
            status_msg = f"Similarity: {similarity_pct}%"

        # Draw Name & Match Label directly ABOVE face bounding box
        cv2.putText(frame, status_msg, (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, theme_color, 2, cv2.LINE_AA)

        # Draw Tech HUD Corner Brackets on Detected Face
        line_len = max(15, int(min(x2 - x1, y2 - y1) * 0.2))
        t = 2
        # Top-Left
        cv2.line(frame, (x1, y1), (x1 + line_len, y1), theme_color, t)
        cv2.line(frame, (x1, y1), (x1, y1 + line_len), theme_color, t)
        # Top-Right
        cv2.line(frame, (x2, y1), (x2 - line_len, y1), theme_color, t)
        cv2.line(frame, (x2, y1), (x2, y1 + line_len), theme_color, t)
        # Bottom-Left
        cv2.line(frame, (x1, y2), (x1 + line_len, y2), theme_color, t)
        cv2.line(frame, (x1, y2), (x1, y2 - line_len), theme_color, t)
        # Bottom-Right
        cv2.line(frame, (x2, y2), (x2 - line_len, y2), theme_color, t)
        cv2.line(frame, (x2, y2), (x2, y2 - line_len), theme_color, t)

        # Draw 5 Facial Landmarks (Eyes, Nose, Mouth Corners)
        for pt in landmarks:
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (0, 255, 255), -1, cv2.LINE_AA)

        # 3. Create Detection Pop-Up Card (Grid arrangement for simultaneous multi-face tracking)
        popup_w, popup_h = 280, 58
        col = i % 2
        row = i // 2
        popup_x1 = 20 + col * 295
        popup_y1 = 20 + row * 68
        popup_x2 = popup_x1 + popup_w
        popup_y2 = popup_y1 + popup_h

        # Render popup if within upper screen boundary
        if popup_y2 < h - 50 and popup_x2 < w - 110:
            # Draw Connecting Pointer Line from Top Center of Face to Pop-Up Card
            face_top_center = (int((x1 + x2) // 2), int(y1))
            card_bottom_center = (int((popup_x1 + popup_x2) // 2), int(popup_y2))
            cv2.line(frame, face_top_center, card_bottom_center, theme_color, 1, cv2.LINE_AA)
            cv2.circle(frame, face_top_center, 4, theme_color, -1, cv2.LINE_AA)

            # Draw Dark Semi-Transparent Pop-Up Card Background
            overlay = frame.copy()
            cv2.rectangle(overlay, (popup_x1, popup_y1), (popup_x2, popup_y2), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

            # Draw Pop-Up Card Border
            cv2.rectangle(frame, (popup_x1, popup_y1), (popup_x2, popup_y2), theme_color, 2, cv2.LINE_AA)

            # Write Pop-Up Card Detection Information
            cv2.putText(frame, status_header, (popup_x1 + 12, popup_y1 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, theme_color, 2, cv2.LINE_AA)
            cv2.putText(frame, status_msg, (popup_x1 + 12, popup_y1 + 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

        # 4. Inset Aligned Face Crop Preview on Right Side for up to 2 faces
        if i < 2:
            aligned_crop = align_face(frame, landmarks)
            if aligned_crop is not None:
                crop_h, crop_w = 100, 100
                resized_crop = cv2.resize(aligned_crop, (crop_w, crop_h))
                
                pip_x2 = w - 20
                pip_x1 = pip_x2 - crop_w
                pip_y1 = 20 + i * 135
                pip_y2 = pip_y1 + crop_h
                
                if pip_y2 < h - 10:
                    frame[pip_y1:pip_y2, pip_x1:pip_x2] = resized_crop
                    cv2.rectangle(frame, (pip_x1, pip_y1), (pip_x2, pip_y2), theme_color, 2)
                    cv2.putText(frame, f"ALIGNED #{i+1}", (pip_x1 + 6, pip_y2 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, theme_color, 1, cv2.LINE_AA)


class FullAttendancePipeline:
    def __init__(self):
        providers = get_gpu_onnx_providers()
        if not providers:
            raise RuntimeError("[GPU ERROR] NVIDIA GeForce RTX 3050 GPU (DmlExecutionProvider/CUDA) is required but not detected!")

        print("=" * 65)
        print("[GPU HARDWARE ACCELERATION] Target: NVIDIA GeForce RTX 3050 Laptop GPU")
        print(f"[GPU HARDWARE ACCELERATION] Requested Providers: {providers}")
        
        # Configure InsightFace SCRFD detector with optimized confidence threshold
        self.app = FaceAnalysis(name='buffalo_s', providers=providers)
        self.app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.50)
        
        # Verify active GPU execution provider from loaded detection session
        active_providers = self.app.models['detection'].session.get_providers()
        print(f"[GPU SUCCESS] Active ONNX Model Execution Provider: {active_providers}")
        print("=" * 65)
        
        print("[NeonDB] Connecting to Neon PostgreSQL...")
        self.db = NeonAttendanceDB()  # Automatically connects using NEON_DATABASE_URL from .env

    def register_new_user(self, cap, user_id, name):
        """Interactive workflow to enroll a new user into Neon DB with live preview and quality validation."""
        print(f"\n--- Starting Registration for {name} ({user_id}) ---")
        
        win_name = "User Registration Engine"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 720)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

        print("Live camera preview active.")
        print("Position your face, then press SPACE, ENTER, or 's' key to START capturing...")

        # Stage 1: Live preview with quality feedback until user triggers start
        started = False
        while not started:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            faces = self.app.get(frame)
            active_faces = []

            if len(faces) > 0:
                face = faces[0]
                is_valid, reason = assess_face_quality(frame, face)
                active_faces.append({
                    'bbox': face.bbox.astype(int),
                    'landmarks': face.kps,
                    'name': "Press SPACE to START" if is_valid else f"Adjust: {reason}",
                    'similarity': 1.0 if is_valid else 0.0,
                    'matched': is_valid,
                    'quality_valid': is_valid
                })

            render_camera_hud_and_popups(frame, active_faces)
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [13, 32, ord('s'), ord('S')]:  # ENTER (13), SPACE (32), 's' or 'S'
                started = True
                print("[GPU REGISTRATION] Starting 3-frame capture sequence...")
            elif key == ord('q'):
                print("Registration cancelled.")
                cv2.destroyWindow(win_name)
                return

        # Stage 2: Capture 3 high-quality frames with quality filtering
        collected_embeddings = []
        last_capture_time = time.time()

        while len(collected_embeddings) < 3:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            faces = self.app.get(frame)
            current_time = time.time()
            active_faces = []

            if len(faces) > 0:
                face = faces[0]
                is_valid, reason = assess_face_quality(frame, face)

                if is_valid and (current_time - last_capture_time >= 0.8):
                    emb = face.embedding / np.linalg.norm(face.embedding)
                    collected_embeddings.append(emb)
                    last_capture_time = current_time
                    print(f"Captured high-quality frame {len(collected_embeddings)}/3")

                active_faces.append({
                    'bbox': face.bbox.astype(int),
                    'landmarks': face.kps,
                    'name': f"Capturing {len(collected_embeddings)}/3" if is_valid else f"Hold Still ({reason})",
                    'similarity': len(collected_embeddings) / 3.0,
                    'matched': is_valid,
                    'quality_valid': is_valid
                })

            render_camera_hud_and_popups(frame, active_faces)
            cv2.imshow(win_name, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Registration cancelled.")
                cv2.destroyWindow(win_name)
                return

        if len(collected_embeddings) == 3:
            # Average 3 normalized vectors for maximum enrollment precision
            mean_emb = np.mean(collected_embeddings, axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)
            
            # Save directly to Neon PostgreSQL Vector Database
            self.db.register_user(user_id, name, mean_emb)
            print("[GPU REGISTRATION] User enrollment completed successfully!")
            
        cv2.destroyWindow(win_name)

    def run_live_attendance(self, cap):
        """Main loop: Decouples Camera UI rendering from GPU AI inference using a background worker thread."""
        print("\n[ASYNC GPU ATTENDANCE] System Running! Press 'q' to stop.\n")

        win_name = "AI Face Attendance System - GPU Accelerated"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 720)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

        # Shared state between UI thread and inference thread
        latest_results = []
        results_lock = threading.Lock()
        running = True

        def inference_worker():
            """Dedicated background thread for GPU InsightFace detection + Neon DB match."""
            nonlocal latest_results
            while running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                # Run heavy GPU AI face detection & landmark extraction
                faces = self.app.get(frame)
                current_results = []

                for face in faces:
                    bbox = face.bbox.astype(int)
                    landmarks = face.kps
                    
                    # Quality assessment: Check size, blur, and tilt
                    is_valid, quality_reason = assess_face_quality(frame, face)
                    
                    if not is_valid:
                        current_results.append({
                            'bbox': bbox,
                            'landmarks': landmarks,
                            'name': quality_reason,
                            'similarity': 0.0,
                            'matched': False,
                            'quality_valid': False
                        })
                        continue

                    # Compute L2-normalized embedding vector & check Neon vector database
                    live_embedding = face.embedding / np.linalg.norm(face.embedding)
                    matched_id, name, similarity = self.db.match_face(live_embedding, threshold=MATCH_THRESHOLD)
                    
                    # Safely log attendance if matched (handles 5-minute cooldown check)
                    if matched_id:
                        self.db.log_attendance(matched_id, name, similarity, cooldown_seconds=COOLDOWN_SECONDS)

                    current_results.append({
                        'bbox': bbox,
                        'landmarks': landmarks,
                        'name': name,
                        'similarity': similarity,
                        'matched': matched_id is not None,
                        'quality_valid': True
                    })

                # Thread-safe swap of the inference results
                with results_lock:
                    latest_results = current_results
                
                # Tiny sleep to prevent unnecessary CPU cycle burning
                time.sleep(0.01)

        # Start the background AI engine thread
        worker_thread = threading.Thread(target=inference_worker, daemon=True)
        worker_thread.start()

        # Main UI Rendering Loop (Runs at maximum webcam hardware frame rate)
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Thread-safe copy of the latest calculated positions
            with results_lock:
                active_faces = list(latest_results)

            # Render Camera HUD, Face Target Guide, Detection Connecting Line & Pop-Up Card
            render_camera_hud_and_popups(frame, active_faces)

            # Render frame instantly to screen
            cv2.imshow(win_name, frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup worker thread signal
        running = False
        worker_thread.join(timeout=1.0)
        cv2.destroyAllWindows()


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    pipeline = FullAttendancePipeline()

    # Initialize ultra-fast threaded webcam stream (640x480 resolution)
    camera = ThreadedWebcam(src=0, width=640, height=480).start()

    if not camera.isOpened():
        print("Error: Could not open camera.")
        exit(1)

    try:
        mode = input("\nSelect Mode:\n ['r'] Register New User\n ['a'] Run Live Attendance\nChoice: ").strip().lower()

        if mode == 'r':
            uid = input("Enter User/Employee ID (e.g., EMP001): ").strip()
            uname = input("Enter User Full Name: ").strip()
            pipeline.register_new_user(camera, uid, uname)
        elif mode == 'a':
            pipeline.run_live_attendance(camera)
        else:
            print("Invalid choice. Exiting.")
    finally:
        camera.stop()
        cv2.destroyAllWindows()