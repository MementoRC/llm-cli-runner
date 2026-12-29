"""Configuration management for MCP Server LLM CLI Runner.

This module handles configuration loading, validation, and provider management.
Follows atomic design with configuration-driven approach (200-300 lines).

Key classes:
    ConfigManager: Main configuration management
    ConfigValidator: Validates configuration data
    EnvironmentLoader: Loads environment variables
    SecurityConfig: API key encryption and security management (alias for APIKeyManager)
    CacheConfig: Cache configuration management

Example:
    >>> manager = ConfigManager("/path/to/config.toml")
    >>> providers = manager.get_enabled_providers()
    >>> config = manager.get_provider_config("gemini")
"""

import base64
import contextlib
import os
import re
import shutil
import stat
import threading
import uuid
from pathlib import Path
from typing import Any, Literal

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef,import-not-found]

import structlog  # type: ignore[import-not-found]
from cryptography.fernet import Fernet  # type: ignore[import-not-found]
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from mcp_server_llm_cli_runner.core.models import ProviderConfig as CoreProviderConfig
from mcp_server_llm_cli_runner.utils.errors import ConfigurationError

# Module-level (not per-instance) so CacheConfig stays copyable/picklable.
_CACHE_ASSIGN_LOCK = threading.RLock()

logger = structlog.get_logger(__name__)


# Define allowed log levels and providers
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
ProviderType = Literal["google", "llama"]


class CacheConfig(BaseModel):
    """Configuration for cache settings.

    This model manages cache configuration including TTL settings,
    size limits, and cache backend selection.

    Attributes:
        enabled: Whether caching is enabled
        backend: Cache backend type ('memory', 'redis', 'file')
        ttl_seconds: Time to live for cache entries in seconds
        max_entries: Maximum number of cache entries
        cleanup_interval_seconds: Interval between cache cleanup operations

    Example:
        >>> cache_config = CacheConfig(
        ...     enabled=True,
        ...     backend='memory',
        ...     ttl_seconds=3600,
        ...     max_entries=1000
        ... )
    """

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = Field(default=True, description="Whether caching is enabled")
    backend: Literal["memory", "redis", "file"] = Field(
        default="memory", description="Cache backend type"
    )
    ttl_seconds: int = Field(
        default=3600,
        description="Time to live for cache entries in seconds",
        ge=0,
        le=86400,
    )
    max_entries: int = Field(
        default=1000, description="Maximum number of cache entries", ge=1, le=100000
    )
    cleanup_interval_seconds: int = Field(
        default=300,
        description="Interval between cache cleanup operations",
        ge=10,
        le=3600,
    )
    redis_url: str | None = Field(
        default=None, description="Redis connection URL (if using redis backend)"
    )
    file_path: str | None = Field(
        default=None, description="File cache path (if using file backend)"
    )

    @model_validator(mode="after")
    def validate_redis_url(self) -> "CacheConfig":
        """Require redis_url when using redis backend (also when it is omitted)."""
        if self.backend == "redis" and not self.redis_url:
            raise ValueError("redis_url is required when using redis backend")
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign with validation; roll back to the prior state if rejected."""
        # Serialize assignment + rollback so a rejected assignment cannot
        # restore a stale snapshot over another thread's successful commit.
        with _CACHE_ASSIGN_LOCK:
            values = self.__dict__.copy()
            live_fields_set = self.__pydantic_fields_set__
            snapshot = set(live_fields_set)
            try:
                super().__setattr__(name, value)
            except ValidationError:
                object.__setattr__(self, "__dict__", values)
                # Restore in place so references to model_fields_set stay valid.
                live_fields_set.clear()
                live_fields_set.update(snapshot)
                object.__setattr__(self, "__pydantic_fields_set__", live_fields_set)
                raise

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, v: str | None, info) -> str | None:
        """Validate file path if using file backend."""
        if info.data.get("backend") == "file" and not v:
            raise ValueError("file_path is required when using file backend")
        return v


class ConfigModel(BaseModel):
    """Basic configuration model for the MCP server.

    This model represents the core configuration for the MCP server,
    including server identification, logging settings, and provider configuration.

    Attributes:
        server_name: Unique identifier for this server instance
        log_level: Logging verbosity level
        enabled_providers: List of provider names that are enabled
        default_provider: The default provider to use for requests
        max_retries: Maximum number of retry attempts for failed requests
        timeout: Global timeout for requests in seconds

    Example:
        >>> config = ConfigModel(
        ...     server_name="mcp-llm-cli-runner",
        ...     enabled_providers=["llama", "google"],
        ...     default_provider="llama"
        ... )
    """

    server_name: str = Field(
        ..., description="Unique identifier for this server instance", min_length=1
    )
    log_level: LogLevel = Field(default="INFO", description="Logging verbosity level")
    enabled_providers: list[str] = Field(
        ..., description="List of provider names that are enabled", min_length=1
    )
    default_provider: str = Field(
        ..., description="The default provider to use for requests"
    )
    max_retries: int = Field(
        default=3,
        description="Maximum number of retry attempts for failed requests",
        ge=0,
        le=10,
    )
    timeout: int = Field(
        default=120,
        description="Global timeout for requests in seconds (CLI LLMs need longer)",
        ge=1,
        le=300,
    )

    @model_validator(mode="after")
    def validate_default_provider(self) -> "ConfigModel":
        """Ensure default_provider is in enabled_providers."""
        if self.default_provider not in self.enabled_providers:
            raise ValueError("default_provider must be one of enabled_providers")
        return self


class APIKeyConfig(BaseModel):
    """Configuration for API keys with encryption support.

    This model manages API key storage and validation for different
    LLM providers, with support for encryption at rest.

    Attributes:
        provider: The LLM provider this key is for
        api_key: The actual API key (may be encrypted)
        is_encrypted: Whether the API key is encrypted

    Example:
        >>> key_config = APIKeyConfig(
        ...     provider="google",
        ...     api_key="AIzaSy...",
        ...     is_encrypted=False
        ... )
    """

    provider: ProviderType = Field(..., description="The LLM provider this key is for")
    api_key: str = Field(
        ..., description="The actual API key (may be encrypted)", min_length=1
    )
    is_encrypted: bool = Field(
        default=False, description="Whether the API key is encrypted"
    )

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Ensure API key is not empty and strip whitespace."""
        if not v or not v.strip():
            raise ValueError("api_key cannot be empty")
        return v.strip()


class ProviderConfig(BaseModel):
    """Provider-specific configuration with quotas and rate limits.

    This model defines configuration for individual LLM providers,
    including rate limiting, quotas, and model-specific settings.

    Attributes:
        name: Unique name for this provider configuration
        endpoint: Optional custom API endpoint URL
        rate_limit: Maximum requests per minute
        quota_limit: Maximum tokens per month
        enabled: Whether this provider is enabled
        timeout: Request timeout in seconds
        model_settings: Model-specific configuration overrides

    Example:
        >>> provider = ProviderConfig(
        ...     name="llama",
        ...     endpoint="http://localhost:8080",
        ...     rate_limit=100,
        ...     model_settings={
        ...         "llama-2-7b-chat": {"max_tokens": 8192}
        ...     }
        ... )
    """

    name: str = Field(
        ..., description="Unique name for this provider configuration", min_length=1
    )
    endpoint: str | None = Field(
        default=None, description="Optional custom API endpoint URL"
    )
    rate_limit: int = Field(
        default=60, description="Maximum requests per minute", gt=0, le=1000
    )
    quota_limit: int = Field(
        default=1000000, description="Maximum tokens per month", gt=0
    )
    enabled: bool = Field(default=True, description="Whether this provider is enabled")
    timeout: int = Field(
        default=120,
        description="Request timeout in seconds (CLI LLMs need longer)",
        ge=1,
        le=300,
    )
    model_settings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Model-specific configuration overrides"
    )

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, v: str | None) -> str | None:
        """Validate endpoint is a proper URL if provided."""
        if v is not None:
            if not v.startswith(("http://", "https://")):
                raise ValueError(
                    "endpoint must be a valid URL starting with http:// or https://"
                )
            # Basic URL validation
            if len(v) < 10 or "." not in v[8:]:  # After https://
                raise ValueError("endpoint must be a valid URL")
        return v

    @field_validator("rate_limit")
    @classmethod
    def validate_rate_limit(cls, v: int) -> int:
        """Ensure rate limit is positive."""
        if v <= 0:
            raise ValueError("rate_limit must be positive")
        return v


class ServerConfig(BaseModel):
    """Main server configuration model.

    Attributes:
        default_provider: Default provider to use
        max_concurrent_requests: Maximum concurrent requests
        request_timeout_seconds: Global request timeout
        enable_metrics: Whether to collect metrics
        log_level: Logging level
        providers: List of provider configurations

    Example:
        >>> config = ServerConfig(
        ...     default_provider="gemini",
        ...     providers=[provider_config1, provider_config2]
        ... )
    """

    default_provider: str | None = "llama"
    max_concurrent_requests: int = Field(default=10, ge=1, le=100)
    request_timeout_seconds: int = Field(
        default=120, ge=1, le=300
    )  # CLI LLMs need longer
    enable_metrics: bool = True
    log_level: str = Field(
        default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$"
    )
    providers: list[CoreProviderConfig] = Field(default_factory=list)

    def get_debug_state(self) -> dict[str, Any]:
        """Return configuration state for debugging.

        Returns:
            Dictionary with configuration information (no sensitive data)
        """
        return {
            "default_provider": self.default_provider,
            "max_concurrent_requests": self.max_concurrent_requests,
            "request_timeout_seconds": self.request_timeout_seconds,
            "enable_metrics": self.enable_metrics,
            "log_level": self.log_level,
            "provider_count": len(self.providers),
            "enabled_providers": [p.name for p in self.providers if p.enabled],
            "provider_types": list({p.provider_type for p in self.providers}),
        }


class APIKeyManager:
    """Manages API key encryption, validation, and secure storage.

    This class provides secure handling of API keys with encryption at rest,
    validation for different providers, and key rotation capabilities.

    Attributes:
        _encryption_key: The Fernet encryption key
        _cipher: The Fernet cipher instance
        _encrypted_keys: Dictionary storing encrypted API keys by provider

    Example:
        >>> manager = APIKeyManager()
        >>> manager.store_encrypted_key("google", "AIzaSy...")
        >>> key = manager.get_decrypted_key("google")
    """

    def __init__(self, encryption_key: bytes | None = None):
        """Initialize API key manager with optional encryption key.

        Args:
            encryption_key: Optional encryption key. If None, generates new key.
        """
        if encryption_key is None:
            self._encryption_key = Fernet.generate_key()
        else:
            self._encryption_key = encryption_key

        self._cipher = Fernet(self._encryption_key)
        self._encrypted_keys: dict[str, str] = {}

        logger.debug("APIKeyManager initialized with encryption support")

    @staticmethod
    def generate_encryption_key() -> bytes:
        """Generate a new Fernet encryption key.

        Returns:
            Base64-encoded Fernet encryption key

        Example:
            >>> key = APIKeyManager.generate_encryption_key()
            >>> manager = APIKeyManager(encryption_key=key)
        """
        return Fernet.generate_key()

    def encrypt_key(self, api_key: str) -> str:
        """Encrypt an API key for secure storage.

        Args:
            api_key: The plaintext API key to encrypt

        Returns:
            Base64-encoded encrypted API key

        Example:
            >>> encrypted = manager.encrypt_key("sk-...")
        """
        try:
            key_bytes = api_key.encode("utf-8")
            encrypted_bytes = self._cipher.encrypt(key_bytes)
            return base64.b64encode(encrypted_bytes).decode("utf-8")
        except Exception as e:
            logger.error("Failed to encrypt API key", error=str(e))
            raise ConfigurationError(f"Failed to encrypt API key: {e}") from e

    def decrypt_key(self, encrypted_key: str) -> str:
        """Decrypt an encrypted API key.

        Args:
            encrypted_key: Base64-encoded encrypted API key

        Returns:
            The plaintext API key

        Raises:
            ConfigurationError: If decryption fails

        Example:
            >>> plaintext = manager.decrypt_key(encrypted_key)
        """
        try:
            encrypted_bytes = base64.b64decode(encrypted_key.encode("utf-8"))
            decrypted_bytes = self._cipher.decrypt(encrypted_bytes)
            return decrypted_bytes.decode("utf-8")
        except Exception as e:
            logger.error("Failed to decrypt API key", error=str(e))
            raise ConfigurationError(f"Failed to decrypt API key: {e}") from e

    def validate_api_key(self, api_key: str, provider: str) -> bool:
        """Validate API key format for specific provider.

        Args:
            api_key: The API key to validate
            provider: The provider name (google, anthropic)

        Returns:
            True if valid, False otherwise

        Raises:
            ValueError: If provider is not supported

        Example:
            >>> is_valid = manager.validate_api_key("AIzaSy...", "google")
        """
        if not api_key or not api_key.strip():
            return False

        api_key = api_key.strip()

        if provider.lower() == "google":
            # Google API keys start with "AIza" and are typically 39 characters
            return (
                api_key.startswith("AIzaSy")
                and len(api_key) >= 20
                and bool(re.match(r"^AIzaSy[A-Za-z0-9_-]+$", api_key))
            )

        elif provider.lower() == "anthropic":
            # Anthropic keys start with "sk-ant-api03-"
            return api_key.startswith("sk-ant-api03-") and len(api_key) >= 30

        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def store_encrypted_key(self, provider: str, api_key: str) -> None:
        """Store an API key in encrypted form.

        Args:
            provider: The provider name
            api_key: The plaintext API key

        Raises:
            ConfigurationError: If the API key is invalid

        Example:
            >>> manager.store_encrypted_key("google", "AIzaSy...")
        """
        if not self.validate_api_key(api_key, provider):
            raise ConfigurationError(f"Invalid API key format for provider: {provider}")

        encrypted_key = self.encrypt_key(api_key)
        self._encrypted_keys[provider] = encrypted_key

        logger.info("API key stored securely", provider=provider)

    def get_decrypted_key(self, provider: str) -> str | None:
        """Retrieve and decrypt an API key.

        Args:
            provider: The provider name

        Returns:
            The decrypted API key or None if not found

        Example:
            >>> key = manager.get_decrypted_key("google")
        """
        encrypted_key = self._encrypted_keys.get(provider)
        if encrypted_key is None:
            return None

        try:
            return self.decrypt_key(encrypted_key)
        except ConfigurationError:
            logger.error("Failed to decrypt stored key", provider=provider)
            return None

    def rotate_encryption_key(self) -> None:
        """Rotate the encryption key, re-encrypting all stored keys.

        This method creates a new encryption key and re-encrypts all
        stored API keys with the new key.

        Example:
            >>> manager.rotate_encryption_key()
        """
        # First, decrypt all existing keys
        decrypted_keys = {}
        for provider, encrypted_key in self._encrypted_keys.items():
            try:
                decrypted_keys[provider] = self.decrypt_key(encrypted_key)
            except ConfigurationError:
                logger.error("Failed to decrypt key during rotation", provider=provider)
                continue

        # Generate new encryption key and cipher
        self._encryption_key = Fernet.generate_key()
        self._cipher = Fernet(self._encryption_key)

        # Re-encrypt all keys with new encryption key
        self._encrypted_keys.clear()
        for provider, api_key in decrypted_keys.items():
            encrypted_key = self.encrypt_key(api_key)
            self._encrypted_keys[provider] = encrypted_key

        logger.info(
            "Encryption key rotated successfully",
            re_encrypted_count=len(decrypted_keys),
        )

    def list_stored_providers(self) -> list[str]:
        """Get list of providers with stored keys.

        Returns:
            List of provider names that have stored keys

        Example:
            >>> providers = manager.list_stored_providers()
        """
        return list(self._encrypted_keys.keys())

    def remove_stored_key(self, provider: str) -> bool:
        """Remove a stored encrypted key.

        Args:
            provider: The provider name

        Returns:
            True if key was removed, False if not found

        Example:
            >>> removed = manager.remove_stored_key("google")
        """
        if provider in self._encrypted_keys:
            del self._encrypted_keys[provider]
            logger.info("API key removed", provider=provider)
            return True
        return False

    def clear_all_keys(self) -> None:
        """Clear all stored encrypted keys.

        Example:
            >>> manager.clear_all_keys()
        """
        count = len(self._encrypted_keys)
        self._encrypted_keys.clear()
        logger.info("All API keys cleared", cleared_count=count)

    def key_exists(self, provider: str) -> bool:
        """Check if a key exists for the provider.

        Args:
            provider: The provider name

        Returns:
            True if key exists, False otherwise

        Example:
            >>> exists = manager.key_exists("google")
        """
        return provider in self._encrypted_keys

    @staticmethod
    def _refuse_symlink(file_path: str) -> None:
        """Raise OSError if file_path is a symlink (a missing path is fine)."""
        try:
            is_link = stat.S_ISLNK(os.lstat(file_path).st_mode)
        except FileNotFoundError:
            return
        if is_link:
            raise OSError(f"{file_path} is a symlink")

    def save_encryption_key(self, file_path: str) -> None:
        """Save the encryption key to a file.

        Args:
            file_path: Path to save the encryption key

        Example:
            >>> manager.save_encryption_key("/secure/path/key.bin")
        """
        tmp_path = os.path.join(
            os.path.dirname(os.path.abspath(file_path)),
            f".{os.path.basename(file_path)}.{uuid.uuid4().hex}.tmp",
        )
        try:
            # Refuse a symlink at the destination (also covers no O_NOFOLLOW)
            self._refuse_symlink(file_path)

            # Write a private temp file, then atomically replace the destination
            # so a failed write leaves any existing key intact.
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(tmp_path, flags, 0o600)
            with os.fdopen(fd, "wb") as f:
                if hasattr(os, "fchmod"):
                    os.fchmod(f.fileno(), 0o600)
                f.write(self._encryption_key)
                f.flush()
                os.fsync(f.fileno())
            self._refuse_symlink(file_path)  # re-check just before the replace
            os.replace(tmp_path, file_path)
            logger.info("Encryption key saved", path=file_path)
        except Exception as e:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise ConfigurationError(f"Failed to save encryption key: {e}") from e

    def load_encryption_key(self, file_path: str) -> None:
        """Load encryption key from a file.

        Args:
            file_path: Path to load the encryption key from

        Example:
            >>> manager.load_encryption_key("/secure/path/key.bin")
        """
        try:
            with open(file_path, "rb") as f:
                self._encryption_key = f.read()
            self._cipher = Fernet(self._encryption_key)
            logger.info("Encryption key loaded", path=file_path)
        except Exception as e:
            raise ConfigurationError(f"Failed to load encryption key: {e}") from e

    def load_from_environment(self, provider: str) -> str | None:
        """Load encrypted API key from environment variables.

        Args:
            provider: The provider name

        Returns:
            Decrypted API key or None if not found

        Example:
            >>> key = manager.load_from_environment("google")
        """
        env_var_name = f"{provider.upper()}_API_KEY_ENCRYPTED"
        encrypted_key = os.getenv(env_var_name)

        if encrypted_key:
            try:
                return self.decrypt_key(encrypted_key)
            except ConfigurationError:
                logger.error(
                    "Failed to decrypt environment key",
                    provider=provider,
                    env_var=env_var_name,
                )
                return None

        return None


# Create alias for SecurityConfig for backward compatibility and test support
SecurityConfig = APIKeyManager


class EnvironmentLoader:
    """Loads configuration from environment variables.

    This utility class provides methods to safely load configuration
    from environment variables with proper validation and type conversion.
    """

    def __init__(self):
        """Initialize the EnvironmentLoader."""
        self._valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

    def get_api_key(self, provider_name: str) -> str | None:
        """Get API key for provider from environment.

        Args:
            provider_name: Name of the provider

        Returns:
            API key if found, None otherwise

        Example:
            >>> loader = EnvironmentLoader()
            >>> key = loader.get_api_key("gemini")
            >>> # Looks for GEMINI_API_KEY, GEMINI_KEY, etc.
        """
        possible_keys = [
            f"{provider_name.upper()}_API_KEY",
            f"{provider_name.upper()}_KEY",
            f"MCP_{provider_name.upper()}_API_KEY",
        ]

        for key in possible_keys:
            value = os.getenv(key)
            if value and value.strip():  # Check for non-empty after stripping
                logger.debug(
                    "Found API key for provider", provider=provider_name, env_var=key
                )
                return value.strip()

        logger.warning(
            "No API key found for provider",
            provider=provider_name,
            checked_vars=possible_keys,
        )
        return None

    def get_server_config(self) -> dict[str, Any]:
        """Load server configuration from environment variables.

        Returns:
            Dictionary with server configuration values

        Raises:
            ValueError: If environment variables contain invalid values

        Example:
            >>> loader = EnvironmentLoader()
            >>> config = loader.get_server_config()
            >>> print(config['log_level'])
        """
        config = {
            "default_provider": os.getenv("MCP_DEFAULT_PROVIDER", "llama"),
            "max_concurrent_requests": self._convert_type(
                os.getenv("MCP_MAX_CONCURRENT", "10"), int
            ),
            "request_timeout_seconds": self._convert_type(
                os.getenv("MCP_REQUEST_TIMEOUT", "30"), int
            ),
            "enable_metrics": self._convert_type(
                os.getenv("MCP_ENABLE_METRICS", "true"), bool
            ),
            "log_level": os.getenv("MCP_LOG_LEVEL", "INFO").upper(),
        }

        # Validate the configuration
        self._validate_required_vars(config)
        return config

    def _convert_type(self, value: str, target_type: type) -> Any:
        """Convert string value to target type.

        Args:
            value: String value to convert
            target_type: Target type for conversion

        Returns:
            Converted value

        Raises:
            ValueError: If conversion fails or type is unsupported

        Example:
            >>> loader = EnvironmentLoader()
            >>> result = loader._convert_type("123", int)
            >>> assert result == 123
        """
        if target_type == str:
            return value

        elif target_type == int:
            try:
                return int(value)
            except ValueError as e:
                raise ValueError(f"Cannot convert '{value}' to integer") from e

        elif target_type == bool:
            # Handle various boolean representations
            true_values = {"true", "1", "yes", "on"}
            false_values = {"false", "0", "no", "off", ""}

            lower_value = value.lower()
            if lower_value in true_values:
                return True
            elif lower_value in false_values:
                return False
            else:
                # Default to False for any unrecognized value
                return False

        elif target_type == list:
            # Convert comma-separated string to list
            if not value:
                return []
            return [item.strip() for item in value.split(",") if item.strip()]

        else:
            raise ValueError(f"Unsupported type conversion: {target_type}")

    def _validate_required_vars(self, config: dict[str, Any]) -> None:
        """Validate required configuration variables.

        Args:
            config: Configuration dictionary to validate

        Raises:
            ValidationError: If validation fails

        Example:
            >>> loader = EnvironmentLoader()
            >>> config = {"default_provider": "llama", "log_level": "INFO"}
            >>> loader._validate_required_vars(config)
        """
        from mcp_server_llm_cli_runner.utils.errors import ValidationError

        # Check required fields
        required_fields = ["default_provider"]
        for field in required_fields:
            if field not in config or not config[field]:
                raise ValidationError(f"Required configuration field missing: {field}")

        # Validate log level
        if config.get("log_level") not in self._valid_log_levels:
            raise ValidationError(
                f"Invalid log level: {config.get('log_level')}. "
                f"Valid levels: {', '.join(sorted(self._valid_log_levels))}"
            )

        # Validate numeric fields
        if "max_concurrent_requests" in config:
            max_concurrent = config["max_concurrent_requests"]
            if not isinstance(max_concurrent, int) or max_concurrent <= 0:
                raise ValidationError(
                    f"max_concurrent_requests must be a positive integer, got: {max_concurrent}"
                )

        if "request_timeout_seconds" in config:
            timeout = config["request_timeout_seconds"]
            if not isinstance(timeout, int) or timeout <= 0:
                raise ValidationError(
                    f"request_timeout_seconds must be a positive integer, got: {timeout}"
                )

    @staticmethod
    def get_api_key_static(provider_name: str) -> str | None:
        """Static method for backward compatibility.

        Args:
            provider_name: Name of the provider

        Returns:
            API key if found, None otherwise

        Example:
            >>> key = EnvironmentLoader.get_api_key("gemini")
        """
        loader = EnvironmentLoader()
        return loader.get_api_key(provider_name)

    @staticmethod
    def get_server_config_static() -> dict[str, Any]:
        """Static method for backward compatibility.

        Returns:
            Dictionary with server configuration values

        Example:
            >>> config = EnvironmentLoader.get_server_config()
        """
        loader = EnvironmentLoader()
        return loader.get_server_config()


# Override the static methods for backward compatibility after class definition
def _static_get_api_key(provider_name: str) -> str | None:
    """Static implementation that calls instance methods directly."""
    possible_keys = [
        f"{provider_name.upper()}_API_KEY",
        f"{provider_name.upper()}_KEY",
        f"MCP_{provider_name.upper()}_API_KEY",
    ]

    for key in possible_keys:
        value = os.getenv(key)
        if value and value.strip():
            logger.debug(
                "Found API key for provider", provider=provider_name, env_var=key
            )
            return value.strip()

    logger.warning(
        "No API key found for provider",
        provider=provider_name,
        checked_vars=possible_keys,
    )
    return None


def _static_get_server_config() -> dict[str, Any]:
    """Static implementation that duplicates instance logic."""
    # Create a temporary loader just for validation
    temp_loader = object.__new__(EnvironmentLoader)
    temp_loader._valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

    # Convert values manually
    def convert_bool(value: str) -> bool:
        true_values = {"true", "1", "yes", "on"}
        return value.lower() in true_values

    config = {
        "default_provider": os.getenv("MCP_DEFAULT_PROVIDER", "llama"),
        "max_concurrent_requests": int(os.getenv("MCP_MAX_CONCURRENT", "10")),
        "request_timeout_seconds": int(os.getenv("MCP_REQUEST_TIMEOUT", "30")),
        "enable_metrics": convert_bool(os.getenv("MCP_ENABLE_METRICS", "true")),
        "log_level": os.getenv("MCP_LOG_LEVEL", "INFO").upper(),
    }

    # Basic validation
    if config.get("log_level") not in temp_loader._valid_log_levels:
        from mcp_server_llm_cli_runner.utils.errors import ValidationError

        raise ValidationError(f"Invalid log level: {config.get('log_level')}")

    return config


# Replace the static methods
EnvironmentLoader.get_api_key = staticmethod(_static_get_api_key)  # type: ignore[assignment]
EnvironmentLoader.get_server_config = staticmethod(_static_get_server_config)  # type: ignore[assignment]


class ConfigManager:
    """Manages configuration loading and provider access.

    This class handles loading configuration from files and environment,
    validates settings, and provides access to provider configurations.

    Attributes:
        config: The loaded and validated server configuration

    Example:
        >>> manager = ConfigManager("/path/to/config.toml")
        >>> providers = manager.get_enabled_providers()
        >>> config = manager.get_provider_config("gemini")
    """

    def __init__(self, config_path: str | None = None):
        """Initialize configuration manager.

        Args:
            config_path: Optional path to configuration file

        Raises:
            ConfigurationError: If configuration is invalid
        """
        self.config_path = config_path
        self.config = None  # Config loaded on demand or via load_configuration()
        self._file_server_data = {}

    def _ensure_config_loaded(self) -> ServerConfig:
        """Ensure configuration is loaded, loading it if necessary."""
        if self.config is None:
            self.config = self._load_configuration()
        return self.config

    def _load_configuration(self) -> ServerConfig:
        """Load and validate configuration from file and environment.

        Returns:
            Validated ServerConfig instance

        Raises:
            ConfigurationError: If configuration is invalid
        """
        # Snapshot mutable state so a failed load leaves it untouched
        prev_file_server_data = getattr(self, "_file_server_data", {})
        prev_encrypted_keys = dict(self.key_manager._encrypted_keys)
        try:
            # Start with file configuration if available
            config_data = {}
            if self.config_path:
                try:
                    config_data = self._load_config_file()
                except ConfigurationError as e:
                    # If file doesn't exist, continue with environment only
                    if "not found" in str(e):
                        logger.warning(
                            f"Configuration file not found: {self.config_path}, using environment only"
                        )
                    else:
                        # Re-raise other configuration errors
                        raise

            # Precedence: explicitly set env var > config file (top level >
            # [server] section) > built-in default. Merge first, then validate,
            # so an invalid file value overridden by an env var is accepted.
            server_data = self._merge_server_data(config_data)
            self._validate_server_config(server_data)
            self._file_server_data = server_data
            for key in self._ENV_SERVER_VARS:
                if key in server_data:
                    config_data[key] = server_data[key]
            default_explicit = "default_provider" in config_data

            # Transform providers dict to list format if needed
            if "providers" in config_data and isinstance(
                config_data["providers"], dict
            ):
                provider_list = []
                for name, provider_config in config_data["providers"].items():
                    provider_config["name"] = name

                    # Map provider names to valid types
                    provider_type_map = {
                        "google": "gemini",  # Map Google to gemini type
                        "llama": "llama",
                        "gemini": "gemini",
                        "agy": "agy",
                        "claude": "anthropic",  # CLI/OAuth, no API key
                        "anthropic": "anthropic",
                    }
                    valid_types = sorted(
                        {"gemini", "agy", "llama", "claude", "anthropic"}
                    )
                    if "provider_type" in provider_config:
                        # An explicit provider_type always wins over the table
                        # name; an empty or None value is invalid, not "unset"
                        explicit_type = provider_config["provider_type"]
                        explicit_str = str(
                            getattr(explicit_type, "value", explicit_type)
                        )
                        if explicit_str not in valid_types:
                            raise ConfigurationError(
                                f"Unknown provider_type '{explicit_str}' for provider "
                                f"'{name}'. Valid provider types: "
                                f"{', '.join(valid_types)}"
                            )
                        resolved_type = (
                            "anthropic" if explicit_str == "claude" else explicit_str
                        )
                    elif name in provider_type_map:
                        resolved_type = provider_type_map[name]
                    else:
                        raise ConfigurationError(
                            f"Unknown provider '{name}' in configuration and no "
                            f"explicit provider_type set. Valid provider types: "
                            f"{', '.join(valid_types)}"
                        )
                    provider_config["provider_type"] = resolved_type

                    # claude uses the CLI's own OAuth login: never read or store
                    # an API key for it (ANTHROPIC_API_KEY must not leak in).
                    is_cli_oauth = resolved_type == "anthropic"
                    if is_cli_oauth:
                        provider_config.pop("api_key", None)

                    # Environment API keys override file API keys
                    env_loader = EnvironmentLoader()
                    env_api_key = None if is_cli_oauth else env_loader.get_api_key(name)
                    if env_api_key:
                        provider_config["api_key"] = env_api_key

                    # Handle encrypted API keys
                    if (
                        not is_cli_oauth
                        and provider_config.get("encrypt_keys", False)
                        and "api_key" in provider_config
                    ):
                        api_key = provider_config["api_key"]
                        if api_key and api_key.strip():
                            # Store API key in encrypted manager
                            self.key_manager.store_encrypted_key(name, api_key)
                            # Keep the key in the config for backward compatibility
                            # The get_provider_config method will return it

                    # Handle model and model_name fields
                    if (
                        "model" in provider_config
                        and "model_name" not in provider_config
                    ):
                        # Use the specified model from config
                        provider_config["model_name"] = provider_config["model"]
                    elif "model_name" not in provider_config:
                        # Add default model_name if neither is present
                        provider_config["model_name"] = self._MODEL_DEFAULTS.get(
                            resolved_type, "default-model"
                        )

                    # Map max_tokens to default_max_tokens for ProviderConfig compatibility
                    if "max_tokens" in provider_config:
                        provider_config["default_max_tokens"] = provider_config[
                            "max_tokens"
                        ]

                    # Handle provider-specific fields that don't map to standard ProviderConfig fields
                    provider_specific = {}
                    standard_fields = {
                        "name",
                        "provider_type",
                        "enabled",
                        "api_key",
                        "endpoint_url",
                        "model_name",
                        "default_max_tokens",
                        "default_temperature",
                        "rate_limit_per_minute",
                        "timeout_seconds",
                        "model",
                        "max_tokens",
                        "encrypt_keys",
                    }

                    for key, value in provider_config.items():
                        if key not in standard_fields:
                            provider_specific[key] = value

                    if provider_specific:
                        provider_config["provider_specific"] = provider_specific

                    provider_list.append(provider_config)
                config_data["providers"] = provider_list

            elif isinstance(config_data.get("providers"), list):
                supported_types = {"gemini", "agy", "llama", "claude", "anthropic"}
                for entry in config_data["providers"]:
                    if not isinstance(entry, dict):
                        continue
                    # claude authenticates via the CLI's own OAuth login: never
                    # keep an API key for it (also applies to list-form entries).
                    if entry.get("name") in ("claude", "anthropic") or str(
                        getattr(entry.get("provider_type"), "value", None)
                        or entry.get("provider_type")
                    ) in ("claude", "anthropic"):
                        entry.pop("api_key", None)
                    if "provider_type" in entry:
                        ptype = entry["provider_type"]
                        ptype_str = str(getattr(ptype, "value", ptype))
                        if ptype_str not in supported_types:
                            raise ConfigurationError(
                                f"Unknown provider type '{ptype_str}' for provider "
                                f"'{entry.get('name', '?')}'. "
                                f"Valid providers: {', '.join(sorted(supported_types))}"
                            )
                        resolved = "anthropic" if ptype_str == "claude" else ptype_str
                        if "model_name" not in entry:
                            entry["model_name"] = entry.get(
                                "model", self._MODEL_DEFAULTS[resolved]
                            )

            # Create default providers if none specified
            if "providers" not in config_data:
                config_data["providers"] = self._create_default_providers()

            # Validate and create configuration
            server_config = ServerConfig(**config_data)
            self._resolve_default_provider(server_config, default_explicit)
            if (server_config.default_provider or "").strip().lower() in (
                "claude",
                "anthropic",
            ):
                logger.warning("claude is explicit-only; default ignored")
            return server_config

        except Exception as e:
            # Roll back partial state so callers never see a mixed configuration
            self._file_server_data = prev_file_server_data
            self.key_manager._encrypted_keys.clear()
            self.key_manager._encrypted_keys.update(prev_encrypted_keys)

            # Check if it's our custom ValidationError
            from mcp_server_llm_cli_runner.utils.errors import (
                ValidationError as CustomValidationError,
            )

            if isinstance(e, CustomValidationError):
                raise
            # Let pydantic ValidationError bubble up directly for tests
            if isinstance(e, ValidationError):
                raise
            raise ConfigurationError(f"Failed to load configuration: {e}") from e

    # Default model_name per resolved provider type
    _MODEL_DEFAULTS = {
        "llama": "llama-2-7b-chat",
        "gemini": "gemini-pro",
        "agy": "default",
        "anthropic": "sonnet",
    }

    # ServerConfig key -> environment variable that overrides it
    _ENV_SERVER_VARS = {
        "default_provider": "MCP_DEFAULT_PROVIDER",
        "max_concurrent_requests": "MCP_MAX_CONCURRENT",
        "request_timeout_seconds": "MCP_REQUEST_TIMEOUT",
        "enable_metrics": "MCP_ENABLE_METRICS",
        "log_level": "MCP_LOG_LEVEL",
    }

    def _get_env_server_overrides(self) -> dict[str, Any]:
        """Return validated server settings for env vars that are actually set."""
        env_config = EnvironmentLoader.get_server_config()  # type: ignore
        overrides = {
            key: env_config[key]
            for key, var in self._ENV_SERVER_VARS.items()
            if var in os.environ
        }
        for key, var in (("host", "MCP_SERVER_HOST"), ("port", "MCP_SERVER_PORT")):
            if var in os.environ:
                overrides[key] = os.environ[var]
        return overrides

    def _merge_server_data(self, config_data: dict[str, Any]) -> dict[str, Any]:
        """Merge server settings: env var > top-level file key > [server] > unset."""
        merged: dict[str, Any] = {}
        file_server = config_data.get("server")
        if isinstance(file_server, dict):
            merged.update(file_server)
        for key in ("host", "port", *self._ENV_SERVER_VARS):
            if key in config_data:
                merged[key] = config_data[key]
        merged.update(self._get_env_server_overrides())
        return merged

    @staticmethod
    def _resolve_default_provider(server_config: ServerConfig, explicit: bool) -> None:
        """Validate an explicit default provider or derive one from enabled ones.

        Raises:
            ConfigurationError: If an explicit default provider is not enabled
        """
        from mcp_server_llm_cli_runner.core.models import resolve_provider_name

        enabled = [p.name for p in server_config.providers if p.enabled]
        current = server_config.default_provider or ""

        def canonical(name: str) -> str:
            return resolve_provider_name(name.strip().lower())[0].strip().lower()

        enabled_lower = {n.strip().lower() for n in enabled}
        enabled_canonical = {canonical(n) for n in enabled}

        if explicit:
            normalized = current.strip().lower()
            resolved = canonical(current)
            if normalized in enabled_lower:
                server_config.default_provider = normalized
                return
            if resolved in enabled_canonical:
                server_config.default_provider = resolved
                return
            raise ConfigurationError(
                f"default_provider '{current}' is not an enabled provider. "
                f"Enabled providers: {', '.join(sorted(enabled)) or 'none'}"
            )

        # Anthropic-type providers (claude) are explicit-only, whatever their name
        candidates = [
            p.name
            for p in server_config.providers
            if p.enabled
            and str(getattr(p.provider_type, "value", p.provider_type)) != "anthropic"
        ]
        for preferred in ("gemini", "llama", "agy"):
            if preferred in candidates:
                server_config.default_provider = preferred
                return
        # No eligible default: None rather than a disabled provider
        server_config.default_provider = sorted(candidates)[0] if candidates else None

    def _load_config_file(self) -> dict[str, Any]:
        """Load configuration from TOML or JSON file.

        Returns:
            Dictionary with configuration data

        Raises:
            ConfigurationError: If file cannot be loaded
        """
        if self.config_path is None:
            raise ConfigurationError("No configuration file path provided")

        config_path = Path(self.config_path)

        if not config_path.exists():
            raise ConfigurationError(f"Configuration file not found: {config_path}")

        try:
            suffix = config_path.suffix.lower()

            if suffix == ".toml":
                with open(config_path, "rb") as f:
                    return tomllib.load(f)
            elif suffix == ".json":
                with open(config_path) as f:
                    import json

                    return json.load(f)
            else:
                raise ConfigurationError(
                    f"Unsupported configuration file format: {suffix}. "
                    "Supported formats: .toml, .json"
                )
        except Exception as e:
            raise ConfigurationError(f"Failed to parse configuration file: {e}") from e

    @staticmethod
    def _coerce_port(port: Any) -> int:
        """Coerce a port value to int and check it is within 1-65535.

        Raises:
            ValidationError: For bools, non-integral numbers, non-numeric
                strings and out-of-range values
        """
        from mcp_server_llm_cli_runner.utils.errors import ValidationError

        if isinstance(port, bool) or not isinstance(port, int | float | str):
            raise ValidationError(f"Port must be a valid integer, got '{port}'")
        try:
            if isinstance(port, float):
                if not port.is_integer():
                    raise ValueError(port)
                port_int = int(port)
            else:
                port_int = int(port)
        except (ValueError, OverflowError) as e:
            raise ValidationError(f"Port must be a valid integer, got '{port}'") from e
        if port_int < 1 or port_int > 65535:
            raise ValidationError(f"Port must be between 1 and 65535, got {port_int}")
        return port_int

    def _validate_server_config(self, server_config: dict[str, Any]) -> None:
        """Validate (and normalise the port of) the merged server settings.

        Args:
            server_config: Merged server configuration dictionary; the port is
                coerced to int in place

        Raises:
            ValidationError: If server configuration is invalid
        """
        from mcp_server_llm_cli_runner.utils.errors import ValidationError

        # Validate port if present (coerced to int, range-checked)
        if "port" in server_config:
            server_config["port"] = self._coerce_port(server_config["port"])

        # Validate host if present
        if "host" in server_config:
            host = server_config["host"]
            if not isinstance(host, str) or not host.strip():
                raise ValidationError(f"Host must be a non-empty string, got '{host}'")

        # Validate log_level if present
        if "log_level" in server_config:
            log_level = server_config["log_level"]
            valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
            if log_level not in valid_levels:
                raise ValidationError(
                    f"Log level must be one of {valid_levels}, got '{log_level}'"
                )

    def _create_default_providers(self) -> list[dict[str, Any]]:
        """Create default provider configurations.

        Returns:
            List of default provider configurations
        """
        defaults = []

        # Gemini provider: DEPRECATED, disabled by default; "gemini" requests are
        # served by agy (see core.models.PROVIDER_ALIASES).
        defaults.append(
            {
                "name": "gemini",
                "provider_type": "gemini",
                "enabled": False,
                "model_name": "gemini-2.5-flash-lite",
            }
        )

        # Agy (Antigravity) provider (CLI-based; "default" lets agy pick its model)
        defaults.append(
            {
                "name": "agy",
                "provider_type": "agy",
                "enabled": shutil.which(os.environ.get("AGY_CLI_PATH") or "agy")
                is not None,
                "model_name": "default",
            }
        )

        # Claude (Claude Code CLI, subscription OAuth, no API key). Registered when
        # the CLI is found, but never auto-routed: explicit provider="claude" only.
        defaults.append(
            {
                "name": "claude",
                "provider_type": "anthropic",
                "enabled": shutil.which(os.environ.get("CLAUDE_CLI_PATH") or "claude")
                is not None,
                "model_name": "sonnet",
            }
        )

        # LLaMA provider (no API key needed for local)
        defaults.append(
            {
                "name": "llama",
                "provider_type": "llama",
                "enabled": True,
                "model_name": "llama-2-7b-chat",
            }
        )

        logger.info("Created default providers", count=len(defaults))
        return defaults

    def get_enabled_providers(self) -> list[str]:
        """Get list of enabled provider names.

        Returns:
            List of enabled provider names
        """
        config = self._ensure_config_loaded()
        return [p.name for p in config.providers if p.enabled]

    def get_provider_config(self, provider_name: str) -> dict[str, Any] | None:
        """Get configuration for specific provider.

        Args:
            provider_name: Name of the provider

        Returns:
            Provider configuration as dictionary or None if not found
        """
        config = self._ensure_config_loaded()
        for provider in config.providers:
            if provider.name == provider_name:
                # Convert to dictionary for integration tests
                config_dict = {
                    "name": provider.name,
                    "provider_type": provider.provider_type,
                    "enabled": provider.enabled,
                    "api_key": provider.api_key,
                    "model": getattr(provider, "model_name", "default-model"),
                    "max_tokens": getattr(provider, "max_tokens", 1000),
                    "model_name": getattr(provider, "model_name", None),
                }

                # Add provider-specific fields from provider_specific dict
                if (
                    hasattr(provider, "provider_specific")
                    and provider.provider_specific
                ):
                    try:
                        # Ensure it's a dict-like object that can be updated
                        if isinstance(provider.provider_specific, dict):
                            config_dict.update(provider.provider_specific)
                    except (TypeError, AttributeError):
                        # Skip if provider_specific is not dict-like (e.g., Mock object)
                        pass

                return config_dict
        return None

    def get_default_provider(self) -> str | None:
        """Get the default provider name.

        Returns:
            Default provider name, or None when no eligible provider is enabled
        """
        config = self._ensure_config_loaded()
        return config.default_provider

    def get_debug_state(self) -> dict[str, Any]:
        """Get complete configuration state for debugging.

        Returns:
            Dictionary with configuration state information
        """
        config = self._ensure_config_loaded()
        return {
            "config_path": self.config_path,
            "server_config": config.get_debug_state(),
            "provider_details": [
                {
                    "name": p.name,
                    "type": p.provider_type,
                    "enabled": p.enabled,
                    "model": p.model_name,
                    "has_api_key": p.api_key is not None,
                }
                for p in config.providers
            ],
        }

    # Integration methods for new interface
    def load_configuration(self) -> None:
        """Load or reload configuration from file and environment.

        This method provides the interface expected by integration tests.
        """
        self.config = self._load_configuration()
        # Drop the merged server-settings cache so it is rebuilt from the new load
        if hasattr(self, "_cached_server_config"):
            delattr(self, "_cached_server_config")
        logger.info(
            "Configuration loaded successfully",
            provider_count=len(self.config.providers),
            enabled_count=len(self.get_enabled_providers()),
        )

    def get_server_config(self) -> dict[str, Any]:
        """Get server configuration as dictionary.

        Returns:
            Dictionary with server configuration values
        """
        # Cache the server config for performance
        if not hasattr(self, "_cached_server_config"):
            # Ensure config is loaded before accessing it
            config = self._ensure_config_loaded()
            # Merged (file + environment) and validated at load time
            server_data = getattr(self, "_file_server_data", {})
            self._cached_server_config = {
                "host": server_data.get("host", "localhost"),
                "port": int(server_data.get("port", 8000)),
                "log_level": config.log_level,
                "default_provider": config.default_provider,
                "max_concurrent_requests": config.max_concurrent_requests,
                "request_timeout_seconds": config.request_timeout_seconds,
                "enable_metrics": config.enable_metrics,
            }
        return self._cached_server_config

    def reload_configuration(self) -> None:
        """Reload configuration from file and environment."""
        # Clear cached configuration
        if hasattr(self, "_cached_server_config"):
            delattr(self, "_cached_server_config")
        # _file_server_data is replaced by a successful load and preserved on failure
        self.load_configuration()

    # API Key Manager integration
    @property
    def key_manager(self) -> APIKeyManager:
        """Get or create API key manager instance."""
        if not hasattr(self, "_key_manager"):
            self._key_manager = APIKeyManager()
        return self._key_manager
