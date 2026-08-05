import cv2
from threading import Thread, Lock

class ThreadedWebcam:
    """
    Dedicated background thread for OpenCV camera capture.
    Prevents webcam lag and buffer bloat by continuously grabbing 
    the newest frame in real-time.
    """
    def __init__(self, src=0, width=640, height=480):
        self.stream = cv2.VideoCapture(src)
        
        # Optimize camera resolution & backend buffer size
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Force minimal hardware buffer

        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.read_lock = Lock()

    def start(self):
        """Starts the camera thread."""
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        """Continuously pulls frames from the camera in background."""
        while not self.stopped:
            grabbed, frame = self.stream.read()
            if not grabbed:
                self.stop()
                break
            
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        """Returns the latest frame instantly (0ms latency)."""
        with self.read_lock:
            if self.frame is None:
                return False, None
            return self.grabbed, self.frame.copy()

    def stop(self):
        """Stops the thread and releases camera resource."""
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

    def isOpened(self):
        return self.stream.isOpened()
