class LLMError(Exception):
    """Base exception for LLM-related failures."""


class LLMConnectionError(LLMError):
    """Raised when the LLM service is unreachable."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its timeout."""


class LLMResponseError(LLMError):
    """Raised when the provider returns an invalid response."""


class LLMIncompleteResponseError(LLMResponseError):
    """Raised when generation stops before completion."""