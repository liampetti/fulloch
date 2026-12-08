"""Shared local llama-server context and cache defaults."""

DEFAULT_LOCAL_CONTEXT = 16_384
DEFAULT_LOCAL_KV_CACHE_TYPE = "q8_0"
DEFAULT_PROMPT_CACHE_MIB = 1024
MAX_PROMPT_CACHE_MIB = 2**31 - 1


def validate_kv_cache_type(value: str) -> None:
    if value not in ("f16", "q8_0", "q4_0"):
        raise ValueError("models.llm.kv_cache_type must be f16, q8_0, or q4_0")


def validate_prompt_cache_mib(value: int) -> int:
    """Accept a bounded MiB value, including zero to disable the cache."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_PROMPT_CACHE_MIB:
        raise ValueError("models.llm.prompt_cache_mib must be a non-negative integer in MiB")
    return value
