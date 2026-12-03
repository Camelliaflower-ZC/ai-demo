"""Encrypted, local runtime settings shared by Streamlit and LangGraph API."""
from __future__ import annotations

import ctypes
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class RuntimeSettingsError(RuntimeError):
    """Raised when encrypted API settings are missing or cannot be read."""


def _settings_path() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeSettingsError("无法定位 Windows 用户配置目录，暂时不能安全保存 API 凭证。")
    return Path(local_app_data) / "JobAssistantDemo" / "api-settings.dpapi"


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_ulong), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise RuntimeSettingsError("API 凭证的安全保存目前需要在 Windows 上运行 demo 和 LangGraph API。")

    crypt32 = ctypes.WinDLL("Crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("Kernel32", use_last_error=True)
    protect = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    protect.restype = ctypes.c_int
    if decrypt:
        protect.argtypes = [ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.POINTER(_DataBlob),
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_DataBlob)]
    else:
        protect.argtypes = [ctypes.POINTER(_DataBlob), ctypes.c_wchar_p, ctypes.POINTER(_DataBlob),
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_DataBlob)]

    source_buffer = ctypes.create_string_buffer(data)
    source = _DataBlob(len(data), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_ubyte)))
    destination = _DataBlob()
    description = "Job Assistant API settings"
    description_arg = None if decrypt else description
    ok = protect(ctypes.byref(source), description_arg, None, None, None, 0x1, ctypes.byref(destination))
    if not ok:
        raise RuntimeSettingsError("Windows 无法解密或加密 API 设置；请重新在 API 设置页保存配置。")
    try:
        return ctypes.string_at(destination.pbData, destination.cbData)
    finally:
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree(ctypes.cast(destination.pbData, ctypes.c_void_p))


def save_runtime_settings(settings: dict[str, Any]) -> None:
    """Persist settings encrypted for the current Windows account only."""
    temporary_path: Path | None = None
    try:
        path = _settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(settings, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        encrypted = _dpapi(serialized, decrypt=False)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="settings-", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(encrypted)
        os.replace(temporary_path, path)
    except RuntimeSettingsError:
        raise
    except Exception as exc:
        raise RuntimeSettingsError("无法安全保存 API 设置；请检查 Windows 用户配置目录权限。") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_runtime_settings(*, required: bool = True) -> dict[str, Any]:
    """Read settings shared with the local LangGraph API without logging secrets."""
    path = _settings_path()
    if not path.exists():
        if required:
            raise RuntimeSettingsError("请先在求职助手「API 设置」页保存模型服务和岗位搜索配置。")
        return {}
    try:
        value = json.loads(_dpapi(path.read_bytes(), decrypt=True).decode("utf-8"))
    except RuntimeSettingsError:
        raise
    except Exception as exc:
        raise RuntimeSettingsError("无法读取已保存的 API 设置；请在 API 设置页重新保存。") from exc
    if not isinstance(value, dict):
        raise RuntimeSettingsError("已保存的 API 设置格式无效；请在 API 设置页重新保存。")
    return value


def runtime_model_config() -> dict[str, str]:
    config = load_runtime_settings().get("model")
    if not isinstance(config, dict):
        raise RuntimeSettingsError("请先在 API 设置页填写并保存模型服务配置。")
    return {str(key): str(value or "") for key, value in config.items()}


def runtime_search_config() -> dict[str, Any]:
    config = load_runtime_settings().get("search")
    if not isinstance(config, dict):
        raise RuntimeSettingsError("请先在 API 设置页填写并保存岗位搜索配置。")
    return dict(config)


class RuntimeChatModel:
    """Resolve the saved model client on each model invocation; never stores its key."""

    @property
    def model_name(self) -> str:
        return runtime_model_config().get("model", "configured model")

    def with_structured_output(self, schema: Any, **kwargs: Any):
        from .services import build_chat_model

        return build_chat_model(runtime_model_config()).with_structured_output(schema, **kwargs)
