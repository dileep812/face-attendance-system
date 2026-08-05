import onnxruntime as ort
from insightface.app import FaceAnalysis

def get_gpu_onnx_providers():
    """Detects available hardware providers, preferring DirectML/CUDA GPU if available."""
    available = ort.get_available_providers()
    providers = []
    
    if 'DmlExecutionProvider' in available:
        providers.append(('DmlExecutionProvider', {'device_id': 0}))
    if 'CUDAExecutionProvider' in available:
        providers.append(('CUDAExecutionProvider', {
            'device_id': 0,
            'arena_extend_strategy': 'kNextPowerOfTwo',
            'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
            'cudnn_conv_algo_search': 'EXHAUSTIVE',
            'do_copy_in_default_stream': True,
        }))
    providers.append('CPUExecutionProvider')
    return providers

class FaceDetector:
    """
    Wrapper class for InsightFace SCRFD face detector with automatic GPU hardware acceleration.
    """
    def __init__(self, model_name='buffalo_s', det_size=(640, 640), providers=None):
        if providers is None:
            providers = get_gpu_onnx_providers()
        
        provider_names = [p[0] if isinstance(p, tuple) else p for p in providers]
        print(f"[FaceDetector] Initializing InsightFace ({model_name}) with providers: {provider_names}...")
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=0, det_size=det_size)

    def detect(self, frame):
        """
        Detects faces in the given frame.
        Returns a list of detected face objects containing bbox and kps (5 landmarks).
        """
        return self.app.get(frame)
