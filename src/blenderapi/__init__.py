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
from .lint import lint_script
from .xray import inspect_universal_3d, xray

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "DEFAULT_BASE_URL",
    "MAX_UPLOAD_BYTES",
    "DEFAULT_UPLOAD_CONCURRENCY",
    "MAX_UPLOAD_CONCURRENCY",
    "BlenderAPIClient",
    "BlenderAPIError",
    "inspect_blend_file",
    "inspect_universal_3d",
    "xray",
    "lint_script",
    "parse_blend_header",
    "validate_api_base_url",
]
