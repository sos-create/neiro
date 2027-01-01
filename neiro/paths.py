from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = app_dir()
BUNDLED_MODELS_DIR = APP_DIR / "models"
BUNDLED_RUNTIME_DIR = APP_DIR / "runtime"


def _registry_workspace() -> Path | None:
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Neiro") as key:
            value, _ = winreg.QueryValueEx(key, "Workspace")
        return Path(value).expanduser().resolve()
    except (OSError, ValueError, TypeError):
        return None


def _default_workspace() -> Path:
    # Keep writable output/cache data beside the per-user installation. The
    # large immutable weights remain under the install's models/ directory.
    return APP_DIR / "Neiro-Data"


def data_dir() -> Path:
    selected = _registry_workspace()
    if selected is not None:
        return selected
    return _default_workspace()


DATA_DIR = data_dir()
MODELS_DIR = DATA_DIR / "models"
RUNTIME_DIR = DATA_DIR / "runtime"
ATTACHMENTS_DIR = DATA_DIR / "attachments"
GENERATED_DIR = DATA_DIR / "generated"
CACHE_DIR = DATA_DIR / "cache"
SOURCE_CACHE_DIR = DATA_DIR / "source-cache"


def ensure_data_dirs() -> None:
    for directory in (
        DATA_DIR, MODELS_DIR, RUNTIME_DIR, ATTACHMENTS_DIR,
        GENERATED_DIR, CACHE_DIR, SOURCE_CACHE_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_data_dir(path: str | Path) -> Path:
    """Persist a writable workspace and update already-imported module paths."""
    global DATA_DIR, MODELS_DIR, RUNTIME_DIR, ATTACHMENTS_DIR
    global GENERATED_DIR, CACHE_DIR, SOURCE_CACHE_DIR

    target = Path(path).expanduser().resolve()
    drive_root = Path(target.anchor).resolve() if target.anchor else target
    if target == drive_root:
        raise ValueError("Нельзя использовать корень диска как папку данных Neiro. Выбери отдельную папку, например D:\\Neiro-Data.")
    if target == APP_DIR:
        raise ValueError("Нельзя использовать папку установки Neiro как папку данных.")
    protected = {Path.home().resolve()}
    if os.name == "nt":
        for env_name in ("WINDIR", "SYSTEMROOT", "LOCALAPPDATA", "APPDATA"):
            value = os.environ.get(env_name)
            if value:
                protected.add(Path(value).resolve())
    if target in protected:
        raise ValueError("Нельзя использовать системную или домашнюю папку целиком. Выбери отдельную папку Neiro.")
    target.mkdir(parents=True, exist_ok=True)
    probe = target / ".neiro-write-test"
    try:
        probe.write_bytes(b"ok")
    except OSError as exc:
        raise OSError(f"Не удаётся записывать в выбранную папку: {target}: {exc}") from exc
    finally:
        probe.unlink(missing_ok=True)

    # Store only a small registry value; this still works when the old
    # workspace ran out of disk space and the new workspace is on another drive.
    if os.name == "nt":
        try:
            import winreg
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Neiro") as key:
                winreg.SetValueEx(key, "Workspace", 0, winreg.REG_SZ, str(target))
        except OSError as exc:
            raise OSError(f"Не удалось сохранить папку Neiro в настройках Windows: {exc}") from exc
    else:
        config_dir = Path.home() / ".config" / "neiro"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "settings.json").write_text(
            json.dumps({"workspace": str(target)}, ensure_ascii=False),
            encoding="utf-8",
        )

    DATA_DIR = target
    MODELS_DIR = target / "models"
    RUNTIME_DIR = target / "runtime"
    ATTACHMENTS_DIR = target / "attachments"
    GENERATED_DIR = target / "generated"
    CACHE_DIR = target / "cache"
    SOURCE_CACHE_DIR = target / "source-cache"

    # Existing modules import path constants by value; refresh these references
    # so scripts, output files, temporary images and caches all move together.
    for module_name in (
        "neiro.paths", "neiro.image_tools", "neiro.ui",
        "neiro.vision", "neiro.pose", "neiro.engines",
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name, value in (
            ("DATA_DIR", DATA_DIR),
            ("MODELS_DIR", MODELS_DIR),
            ("RUNTIME_DIR", RUNTIME_DIR),
            ("ATTACHMENTS_DIR", ATTACHMENTS_DIR),
            ("GENERATED_DIR", GENERATED_DIR),
            ("CACHE_DIR", CACHE_DIR),
            ("SOURCE_CACHE_DIR", SOURCE_CACHE_DIR),
        ):
            if hasattr(module, name):
                setattr(module, name, value)

    ensure_data_dirs()
    return target
