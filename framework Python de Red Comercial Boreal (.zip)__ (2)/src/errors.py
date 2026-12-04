import logging
from functools import wraps
from typing import Any, Callable


class ErrorLogging:
    @staticmethod
    def log_errors(operation: str) -> Callable:
        def decorate(method: Callable) -> Callable:
            @wraps(method)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                try:
                    return method(*args, **kwargs)
                except Exception:
                    logging.getLogger(method.__module__).exception(
                        "%s failed", operation
                    )
                    raise

            return wrapped

        return decorate
