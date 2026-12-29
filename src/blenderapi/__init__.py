"""BlenderAPI zero-dependency Python SDK and CLI."""

from .client import (
    DEFAULT_BASE_URL,
    MAX_UPLOAD_BYTES,
    DEFAULT_UPLOAD_CONCURRENCY,
    MAX_UPLOAD_CONCURRENCY,
    BlenderAPIClient,
    BlenderAPIError,
    inspect_blend_file,
    parse_blend_header,
    validate_api_base_url,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_BASE_URL",
    "MAX_UPLOAD_BYTES",
    "DEFAULT_UPLOAD_CONCURRENCY",
    "MAX_UPLOAD_CONCURRENCY",
    "BlenderAPIClient",
    "BlenderAPIError",
    "inspect_blend_file",
    "parse_blend_header",
    "validate_api_base_url",
]
