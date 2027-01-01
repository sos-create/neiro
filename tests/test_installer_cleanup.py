from pathlib import Path


INSTALLER_SCRIPT = Path(__file__).resolve().parents[1] / "installer" / "Neiro.iss"


def test_installer_removes_old_models_runtimes_and_temporary_cache():
    script = INSTALLER_SCRIPT.read_text(encoding="utf-8")
    required_deletes = (
        '"{app}\\models"',
        '"{app}\\runtime"',
        '"{code:GetWorkspacePath}\\models"',
        '"{code:GetWorkspacePath}\\runtime"',
        '"{code:GetWorkspacePath}\\cache"',
        '"{code:GetWorkspacePath}\\source-cache"',
        '"{code:GetWorkspacePath}\\*.dgl"',
        '"{code:GetWorkspacePath}\\neiro-sd-*.log"',
    )
    for entry in required_deletes:
        assert entry in script


def test_installer_preserves_generated_images_and_user_attachments():
    script = INSTALLER_SCRIPT.read_text(encoding="utf-8")
    install_delete = script.split("[InstallDelete]", 1)[1].split("[Files]", 1)[0].casefold()
    assert "\\generated" not in install_delete
    assert "\\attachments" not in install_delete
    assert "function GetWorkspacePath" in script
    assert "IsSafeWorkspacePath" in script


def test_installer_only_cleans_known_neiro_workspace_subfolders():
    script = INSTALLER_SCRIPT.read_text(encoding="utf-8")
    assert "Software\\Neiro" in script
    assert "Workspace" in script
    assert "ExpandConstant('{win}')" in script
    assert "ExpandConstant('{sys}')" in script
    assert "GetEnv('USERPROFILE')" in script
    assert "DriveRoot" in script
