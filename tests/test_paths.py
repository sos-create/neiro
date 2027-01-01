from __future__ import annotations

from pathlib import Path

import pytest

from neiro.paths import APP_DIR, set_data_dir


def test_workspace_refuses_drive_root(tmp_path):
    root = Path(tmp_path.anchor)
    with pytest.raises(ValueError, match="корень диска"):
        set_data_dir(root)


def test_workspace_refuses_install_directory():
    with pytest.raises(ValueError, match="папку установки"):
        set_data_dir(APP_DIR)
