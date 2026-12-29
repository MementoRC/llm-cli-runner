"""Tests for config precedence, default provider, provider type and key file fixes."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from mcp_server_llm_cli_runner.utils.config import (
    APIKeyManager,
    CacheConfig,
    ConfigManager,
)
from mcp_server_llm_cli_runner.utils.errors import ConfigurationError, ValidationError

_ENV_VARS = (
    "MCP_DEFAULT_PROVIDER",
    "MCP_MAX_CONCURRENT",
    "MCP_REQUEST_TIMEOUT",
    "MCP_ENABLE_METRICS",
    "MCP_LOG_LEVEL",
    "MCP_SERVER_HOST",
    "MCP_SERVER_PORT",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _write(tmp_path: Path, content: str) -> str:
    path = tmp_path / "config.toml"
    path.write_text(content)
    return str(path)


SERVER_FILE = """
[server]
host = "10.1.2.3"
port = 9100
log_level = "DEBUG"
max_concurrent_requests = 7
request_timeout_seconds = 45
enable_metrics = false

[providers.llama]
enabled = true
"""


class TestEnvPrecedence:
    def test_file_values_kept_without_env(self, tmp_path: Path) -> None:
        manager = ConfigManager(_write(tmp_path, SERVER_FILE))
        server = manager.get_server_config()
        assert server["host"] == "10.1.2.3"
        assert server["port"] == 9100
        assert server["log_level"] == "DEBUG"
        assert server["max_concurrent_requests"] == 7
        assert server["request_timeout_seconds"] == 45
        assert server["enable_metrics"] is False

    def test_env_overrides_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MCP_LOG_LEVEL", "error")
        monkeypatch.setenv("MCP_MAX_CONCURRENT", "3")
        monkeypatch.setenv("MCP_SERVER_PORT", "9200")
        server = ConfigManager(_write(tmp_path, SERVER_FILE)).get_server_config()
        assert server["log_level"] == "ERROR"
        assert server["max_concurrent_requests"] == 3
        assert server["port"] == 9200
        assert server["request_timeout_seconds"] == 45

    def test_builtin_defaults_without_file_or_env(self) -> None:
        server = ConfigManager().get_server_config()
        assert server["log_level"] == "INFO"
        assert server["max_concurrent_requests"] == 10


class TestDefaultProvider:
    def test_only_llama_enabled_defaults_to_llama(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "[providers.gemini]\nenabled = false\n[providers.llama]\nenabled = true\n",
        )
        assert ConfigManager(path).get_default_provider() == "llama"

    def test_gemini_preferred_when_enabled(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "[providers.llama]\nenabled = true\n[providers.gemini]\nenabled = true\n",
        )
        assert ConfigManager(path).get_default_provider() == "gemini"

    def test_explicit_default_kept_when_enabled(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            'default_provider = "llama"\n'
            "[providers.gemini]\nenabled = true\n[providers.llama]\nenabled = true\n",
        )
        assert ConfigManager(path).get_default_provider() == "llama"

    def test_explicit_default_disabled_raises(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            'default_provider = "gemini"\n'
            "[providers.gemini]\nenabled = false\n[providers.llama]\nenabled = true\n",
        )
        with pytest.raises(ConfigurationError, match="default_provider 'gemini'"):
            ConfigManager(path).get_default_provider()

    @pytest.mark.parametrize(
        ("default", "table", "expected"),
        [
            ("agy", "gemini", "agy"),
            ("claude", "anthropic", "claude"),
            ("gemini", "agy", "agy"),
            ("anthropic", "claude", "claude"),
        ],
    )
    def test_explicit_default_alias_aware(
        self, tmp_path: Path, default: str, table: str, expected: str
    ) -> None:
        path = _write(
            tmp_path,
            f'default_provider = "{default}"\n[providers.{table}]\nenabled = true\n',
        )
        assert ConfigManager(path).get_default_provider() == expected

    @pytest.mark.parametrize("raw", ["LLAMA", " llama ", " Llama"])
    def test_explicit_default_normalized(self, tmp_path: Path, raw: str) -> None:
        path = _write(
            tmp_path,
            f'default_provider = "{raw}"\n[providers.llama]\nenabled = true\n',
        )
        default = ConfigManager(path).get_default_provider()
        assert default == "llama"
        from mcp_server_llm_cli_runner.core.models import ProviderType

        assert ProviderType(default) is ProviderType.LLAMA

    def test_alias_default_still_rejected_when_disabled(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            'default_provider = "agy"\n'
            "[providers.gemini]\nenabled = false\n[providers.llama]\nenabled = true\n",
        )
        with pytest.raises(ConfigurationError, match="not an enabled provider"):
            ConfigManager(path).get_default_provider()

    def test_explicit_env_default_disabled_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MCP_DEFAULT_PROVIDER", "gemini")
        path = _write(
            tmp_path,
            "[providers.gemini]\nenabled = false\n[providers.llama]\nenabled = true\n",
        )
        with pytest.raises(ConfigurationError, match="not an enabled provider"):
            ConfigManager(path).get_default_provider()


class TestProviderType:
    def test_explicit_provider_type_wins_over_name(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            '[providers.llama]\nprovider_type = "agy"\nenabled = true\n',
        )
        manager = ConfigManager(path)
        assert str(manager.get_provider_config("llama")["provider_type"]) == "agy"

    def test_unknown_name_without_type_raises(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[providers.mystery]\nenabled = true\n")
        with pytest.raises(ConfigurationError) as exc:
            ConfigManager(path).get_enabled_providers()
        assert "mystery" in str(exc.value)
        assert "llama" in str(exc.value)

    def test_unknown_name_with_explicit_type_allowed(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            '[providers.mine]\nprovider_type = "llama"\nenabled = true\n',
        )
        manager = ConfigManager(path)
        assert str(manager.get_provider_config("mine")["provider_type"]) == "llama"

    def test_known_name_still_inferred(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[providers.google]\nenabled = true\n")
        manager = ConfigManager(path)
        assert str(manager.get_provider_config("google")["provider_type"]) == "gemini"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions only")
class TestKeyFilePermissions:
    def test_new_key_file_is_owner_only(self, tmp_path: Path) -> None:
        path = tmp_path / "key.bin"
        APIKeyManager().save_encryption_key(str(path))
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    def test_existing_loose_file_tightened(self, tmp_path: Path) -> None:
        path = tmp_path / "key.bin"
        path.write_bytes(b"old")
        os.chmod(path, 0o644)
        manager = APIKeyManager()
        manager.save_encryption_key(str(path))
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert path.read_bytes() == manager._encryption_key

    @pytest.mark.parametrize("umask", [0o000, 0o077])
    def test_mode_independent_of_umask(self, tmp_path: Path, umask: int) -> None:
        path = tmp_path / "key.bin"
        old = os.umask(umask)
        try:
            APIKeyManager().save_encryption_key(str(path))
        finally:
            os.umask(old)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    def test_failed_write_keeps_old_key_and_leaves_no_temp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "key.bin"
        path.write_bytes(b"old-key")

        def boom(fd: int) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(os, "fsync", boom)
        with pytest.raises(ConfigurationError, match="disk full"):
            APIKeyManager().save_encryption_key(str(path))
        assert path.read_bytes() == b"old-key"
        assert [p.name for p in tmp_path.iterdir()] == ["key.bin"]

    def test_symlink_refused_and_target_untouched(self, tmp_path: Path) -> None:
        target = tmp_path / "target.bin"
        target.write_bytes(b"original")
        os.chmod(target, 0o644)
        link = tmp_path / "key.bin"
        link.symlink_to(target)
        with pytest.raises(ConfigurationError):
            APIKeyManager().save_encryption_key(str(link))
        assert target.read_bytes() == b"original"
        assert stat.S_IMODE(os.stat(target).st_mode) == 0o644


LLAMA_ONLY = "[providers.llama]\nenabled = true\n"


class TestServerMerge:
    def test_top_level_wins_over_server_section(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            'log_level = "WARNING"\nport = 9300\nhost = "top"\n'
            '[server]\nlog_level = "DEBUG"\nport = 9100\nhost = "sec"\n' + LLAMA_ONLY,
        )
        server = ConfigManager(path).get_server_config()
        assert server["log_level"] == "WARNING"
        assert server["port"] == 9300
        assert server["host"] == "top"

    def test_env_overrides_invalid_file_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(
            tmp_path, '[server]\nlog_level = "BOGUS"\nport = 99999\n' + LLAMA_ONLY
        )
        monkeypatch.setenv("MCP_LOG_LEVEL", "INFO")
        monkeypatch.setenv("MCP_SERVER_PORT", "8123")
        server = ConfigManager(path).get_server_config()
        assert server["log_level"] == "INFO"
        assert server["port"] == 8123

    def test_invalid_file_value_without_env_rejected(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[server]\nport = 99999\n" + LLAMA_ONLY)
        with pytest.raises(ValidationError, match="Port"):
            ConfigManager(path).get_server_config()

    @pytest.mark.parametrize("port", ["70000", "0", "abc"])
    def test_env_port_validated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: str
    ) -> None:
        monkeypatch.setenv("MCP_SERVER_PORT", port)
        with pytest.raises(ValidationError):
            ConfigManager(_write(tmp_path, LLAMA_ONLY)).get_server_config()

    def test_env_host_override_and_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path, '[server]\nhost = "file"\n' + LLAMA_ONLY)
        monkeypatch.setenv("MCP_SERVER_HOST", "envhost")
        assert ConfigManager(path).get_server_config()["host"] == "envhost"
        monkeypatch.setenv("MCP_SERVER_HOST", "  ")
        with pytest.raises(ValidationError):
            ConfigManager(path).get_server_config()

    def test_explicit_timeout_and_false_metrics_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(
            tmp_path,
            "[server]\nrequest_timeout_seconds = 45\nenable_metrics = true\n"
            + LLAMA_ONLY,
        )
        monkeypatch.setenv("MCP_REQUEST_TIMEOUT", "60")
        monkeypatch.setenv("MCP_ENABLE_METRICS", "false")
        server = ConfigManager(path).get_server_config()
        assert server["request_timeout_seconds"] == 60
        assert server["enable_metrics"] is False

    def test_request_timeout_defaults_to_120(self, tmp_path: Path) -> None:
        server = ConfigManager(_write(tmp_path, LLAMA_ONLY)).get_server_config()
        assert server["request_timeout_seconds"] == 120


class TestDefaultProviderSelection:
    def test_agy_fallback(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "[providers.gemini]\nenabled = false\n[providers.llama]\nenabled = false\n"
            "[providers.agy]\nenabled = true\n",
        )
        assert ConfigManager(path).get_default_provider() == "agy"

    def test_alphabetical_fallback_for_custom_names(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            '[providers.zeta]\nprovider_type = "llama"\nenabled = true\n'
            '[providers.alpha]\nprovider_type = "llama"\nenabled = true\n',
        )
        assert ConfigManager(path).get_default_provider() == "alpha"

    @pytest.mark.parametrize(
        "toml",
        [
            "[providers.claude]\nenabled = true\n",
            '[providers.mine]\nprovider_type = "claude"\nenabled = true\n',
        ],
    )
    def test_claude_only_has_no_default(self, tmp_path: Path, toml: str) -> None:
        assert ConfigManager(_write(tmp_path, toml)).get_default_provider() is None

    def test_all_disabled_has_no_default(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "[providers.llama]\nenabled = false\n[providers.agy]\nenabled = false\n",
        )
        assert ConfigManager(path).get_default_provider() is None

    def test_env_default_overrides_file_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(
            tmp_path,
            'default_provider = "gemini"\n'
            "[providers.gemini]\nenabled = true\n[providers.llama]\nenabled = true\n",
        )
        monkeypatch.setenv("MCP_DEFAULT_PROVIDER", "llama")
        assert ConfigManager(path).get_default_provider() == "llama"


class TestPortAndReload:
    @pytest.mark.parametrize("port", ["65536.5", "true", "0"])
    def test_env_port_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: str
    ) -> None:
        monkeypatch.setenv("MCP_SERVER_PORT", port)
        with pytest.raises(ValidationError):
            ConfigManager(_write(tmp_path, LLAMA_ONLY)).get_server_config()

    @pytest.mark.parametrize("value", ["65536.5", "true", "70000"])
    @pytest.mark.parametrize("layout", ["top", "section"])
    def test_file_port_rejected_any_location(
        self, tmp_path: Path, value: str, layout: str
    ) -> None:
        body = f"port = {value}\n" if layout == "top" else f"[server]\nport = {value}\n"
        path = _write(tmp_path, body + LLAMA_ONLY)
        with pytest.raises(ValidationError):
            ConfigManager(path).get_server_config()

    def test_integral_float_port_coerced_to_int(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[server]\nport = 8080.0\n" + LLAMA_ONLY)
        port = ConfigManager(path).get_server_config()["port"]
        assert port == 8080
        assert isinstance(port, int)

    def test_load_configuration_invalidates_server_cache(self, tmp_path: Path) -> None:
        path = Path(_write(tmp_path, "[server]\nport = 9100\n" + LLAMA_ONLY))
        manager = ConfigManager(str(path))
        assert manager.get_server_config()["port"] == 9100
        path.write_text("[server]\nport = 9200\n" + LLAMA_ONLY)
        manager.load_configuration()
        assert manager.get_server_config()["port"] == 9200


class TestIssue31:
    def test_load_configuration_returns_latest_cached_settings(
        self, tmp_path: Path
    ) -> None:
        path_a = _write(tmp_path, "[server]\nport = 9100\n" + LLAMA_ONLY)
        manager = ConfigManager(path_a)
        manager.load_configuration()
        assert manager.get_server_config()["port"] == 9100
        path_b = tmp_path / "b.toml"
        path_b.write_text("[server]\nport = 9200\n" + LLAMA_ONLY)
        manager.config_path = str(path_b)
        manager.load_configuration()
        assert manager.get_server_config()["port"] == 9200

    @pytest.mark.parametrize("port", ["0", "70000"])
    def test_env_port_out_of_range_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: str
    ) -> None:
        monkeypatch.setenv("MCP_SERVER_PORT", port)
        with pytest.raises(ValidationError):
            ConfigManager(_write(tmp_path, LLAMA_ONLY)).get_server_config()

    def test_env_port_in_range_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MCP_SERVER_PORT", "8080")
        server = ConfigManager(_write(tmp_path, LLAMA_ONLY)).get_server_config()
        assert server["port"] == 8080

    def test_cache_redis_without_url_rejected(self) -> None:
        with pytest.raises(PydanticValidationError, match="redis_url"):
            CacheConfig(backend="redis")

    def test_cache_redis_with_url_accepted(self) -> None:
        cfg = CacheConfig(backend="redis", redis_url="redis://localhost:6379/0")
        assert cfg.redis_url == "redis://localhost:6379/0"

    def test_cache_default_accepted(self) -> None:
        assert CacheConfig().backend == "memory"

    def test_cache_assigning_redis_backend_without_url_rejected(self) -> None:
        cfg = CacheConfig()
        with pytest.raises(PydanticValidationError, match="redis_url"):
            cfg.backend = "redis"

    def test_cache_rejected_backend_assignment_preserves_state(self) -> None:
        cfg = CacheConfig()
        before = cfg.model_dump()
        fields_before = set(cfg.model_fields_set)
        held_ref = cfg.model_fields_set
        with pytest.raises(PydanticValidationError, match="redis_url"):
            cfg.backend = "redis"
        assert cfg.backend == "memory"
        assert cfg.model_dump() == before
        assert cfg.model_fields_set == fields_before
        assert held_ref == fields_before
        assert held_ref is cfg.model_fields_set

    def test_cache_rejected_redis_url_clear_preserves_state(self) -> None:
        url = "redis://localhost:6379/0"
        cfg = CacheConfig(backend="redis", redis_url=url)
        with pytest.raises(PydanticValidationError, match="redis_url"):
            cfg.redis_url = None
        assert cfg.redis_url == url
        assert cfg.backend == "redis"

    def test_cache_valid_assignment_still_applies(self) -> None:
        cfg = CacheConfig()
        cfg.redis_url = "redis://localhost:6379/0"
        cfg.backend = "redis"
        assert cfg.backend == "redis"
        assert cfg.redis_url == "redis://localhost:6379/0"


class TestListProviderEntries:
    def test_empty_provider_type_raises_configuration_error(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "config.json"
        path.write_text('{"providers": [{"name": "llama", "provider_type": ""}]}')
        with pytest.raises(ConfigurationError, match="provider type"):
            ConfigManager(str(path)).get_enabled_providers()

    def test_model_default_follows_resolved_type(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        path.write_text(
            '{"providers": [{"name": "llama", "provider_type": "agy",'
            ' "enabled": true}]}'
        )
        config = ConfigManager(str(path)).get_provider_config("llama")
        assert config is not None
        assert config["model_name"] == "default"


class TestProviderTypeEdgeCases:
    def test_empty_provider_type_raises(self, tmp_path: Path) -> None:
        path = _write(tmp_path, '[providers.llama]\nprovider_type = ""\n')
        with pytest.raises(ConfigurationError, match="provider_type"):
            ConfigManager(path).get_enabled_providers()

    def test_model_default_follows_resolved_type(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path, '[providers.llama]\nprovider_type = "agy"\nenabled = true\n'
        )
        config = ConfigManager(path).get_provider_config("llama")
        assert config is not None
        assert config["model_name"] == "default"
