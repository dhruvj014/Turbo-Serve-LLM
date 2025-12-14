import logging
import time

logger = logging.getLogger(__name__)

class KVCacheManager:
    """
    Manages KV Cache allocation and reuse.
    
    In a real system (like vLLM), this would manage PagedAttention blocks.
    Here, we simulate the logic of tracking cache keys and hits to demonstrate the concept.
    """
    def __init__(self):
        # Maps request_id -> (start_time, last_access_time)
        # In real PagedAttention, this would map block tables.
        self.active_sequences = {}
        self.hits = 0
        self.misses = 0

    def allocate(self, request_id: str):
        """
        Allocate KV cache for a new request.
        """
        if request_id in self.active_sequences:
            logger.info(f"KV Cache Hit: Reusing cache for {request_id}")
            self.hits += 1
            self.active_sequences[request_id] = (self.active_sequences[request_id][0], time.time())
            return True # Cache hit
        else:
            logger.debug(f"KV Cache Miss: Allocating for {request_id}")
            self.misses += 1
            self.active_sequences[request_id] = (time.time(), time.time())
            return False # Cache miss

    def free(self, request_id: str):
        """
        Free KV cache resources.
        """
        if request_id in self.active_sequences:
            del self.active_sequences[request_id]
            logger.debug(f"Freed KV cache for {request_id}")

    def get_stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "active_seqs": len(self.active_sequences)
        }
