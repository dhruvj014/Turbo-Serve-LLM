import asyncio
import logging
from functools import wraps

logger = logging.getLogger(__name__)

def retry_with_backoff(retries=3, backoff_in_seconds=1):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            x = 0
            while True:
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    if x == retries:
                        logger.error(f"Max retries reached: {e}")
                        raise
                    else:
                        logger.warning(f"Error {e}, retrying in {backoff_in_seconds}s...")
                        await asyncio.sleep(backoff_in_seconds)
                        x += 1
                        backoff_in_seconds *= 2 # Exponential backoff
        return wrapper
    return decorator
