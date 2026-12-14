"""CUDA device memory sampled every 10 ms; includes other GPU processes."""
import threading
import time
import torch

def used_memory():
    if not torch.cuda.is_available():
        return 0
    free, total = torch.cuda.mem_get_info()
    return total - free

class Benchmark:
    def __init__(self):
        self.before_load = used_memory()
        self.started = time.perf_counter()

    def loaded(self):
        self.load_time = time.perf_counter() - self.started
        self.load_memory = max(used_memory() - self.before_load, 0) / 1024**2

    def measure(self, infer):
        peak = used_memory()
        stopped = threading.Event()
        def monitor():
            nonlocal peak
            while not stopped.wait(0.01):
                peak = max(peak, used_memory())
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        start = time.perf_counter()
        try:
            result = infer()
            elapsed = time.perf_counter() - start
            peak = max(peak, used_memory())
        finally:
            stopped.set()
            thread.join()
        return result, {
            "load_time_s": round(self.load_time, 3),
            "gpu_load_peak_mb": round(self.load_memory, 2),
            "inference_time_s": round(elapsed, 3),
            "gpu_inference_peak_mb": round(max(peak - self.before_load, 0) / 1024**2, 2),
        }
