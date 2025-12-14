import logging
import time

logger = logging.getLogger(__name__)

class CudaGraphManager:
    """
    Python wrapper for the C++ CudaGraphRunner.
    Ensures safe loading of the shared library.
    """
    def __init__(self):
        self._backend = None
        self._runner = None
        
    def initialize(self, batch_size=128, seq_len=1024):
        try:
            # Try to import the compiled extension
            # It might be in the same directory if cmake installed it properly
            from . import turbo_serve_backend
            self._backend = turbo_serve_backend
            logger.info("Successfully loaded C++ backend")
            
            self._runner = self._backend.CudaGraphRunner(batch_size, seq_len)
            self._runner.capture()
            logger.info("CUDA Graph Captured")
            
        except ImportError as e:
            logger.warning(f"Could not load C++ backend ({e}). Using Python fallback (simulation).")
            self._backend = None

    def run_decode(self, use_graph=True) -> float:
        """
        Runs the decode step and returns time in ms.
        """
        if not self._backend or not self._runner:
            # Simulation
            time.sleep(0.005) # 5ms
            return 5.0
            
        if use_graph:
            return self._runner.replay()
        else:
            return self._runner.run_standard()
