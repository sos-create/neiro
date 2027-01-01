#define MyAppName "Neiro"
#define MyAppVersion "1.2.1"
#define MyAppPublisher "Neiro"
#define MyAppExeName "Neiro.exe"

[Setup]
AppId={{B1A7FC4A-E1F8-4AF3-891E-6BAE9C0D9A44}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\Neiro
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
WizardStyle=modern
Uninstallable=yes
CloseApplications=yes
RestartIfNeededByRun=no
OutputDir=..\dist-installer
OutputBaseFilename=Neiro-Setup
Compression=none
SolidCompression=no
DiskSpanning=no
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные ярлыки:"; Flags: unchecked

[InstallDelete]
; Remove all old bundled neural models and CPU runtimes before copying the new single-model bundle.
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\runtime"
; Remove old downloaded models and disposable caches from the previously selected Neiro workspace.
; Generated images and user attachments are deliberately preserved.
Type: filesandordirs; Name: "{code:GetWorkspacePath}\models"
Type: filesandordirs; Name: "{code:GetWorkspacePath}\runtime"
Type: filesandordirs; Name: "{code:GetWorkspacePath}\cache"
Type: filesandordirs; Name: "{code:GetWorkspacePath}\source-cache"
Type: files; Name: "{code:GetWorkspacePath}\*.dgl"
Type: files; Name: "{code:GetWorkspacePath}\neiro-sd-*.log"

[Files]
Source: "..\dist\Neiro.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bundle\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: ".cache\*;*.lock"

[Icons]
Name: "{autoprograms}\Neiro"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\Neiro"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Запустить Neiro"; Flags: nowait postinstall skipifsilent

[Code]
function IsSafeWorkspacePath(const Candidate: string): Boolean;
var
  ExpandedPath: string;
  DriveRoot: string;
  ProtectedPath: string;
begin
  Result := False;
  if Trim(Candidate) = '' then
    Exit;

  ExpandedPath := RemoveBackslashUnlessRoot(ExpandFileName(Candidate));
  DriveRoot := ExtractFileDrive(ExpandedPath) + '\';

  { Never recursively delete from a drive root, Windows/system folders, the user profile, Program Files, or the app root. }
  if CompareText(ExpandedPath, DriveRoot) = 0 then
    Exit;
  if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandConstant('{app}'))) = 0 then
    Exit;

  ProtectedPath := RemoveBackslashUnlessRoot(ExpandConstant('{win}'));
  if CompareText(ExpandedPath, ProtectedPath) = 0 then
    Exit;
  ProtectedPath := RemoveBackslashUnlessRoot(ExpandConstant('{sys}'));
  if CompareText(ExpandedPath, ProtectedPath) = 0 then
    Exit;

  ProtectedPath := GetEnv('USERPROFILE');
  if ProtectedPath <> '' then
    if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandFileName(ProtectedPath))) = 0 then
      Exit;

  ProtectedPath := GetEnv('ProgramFiles');
  if ProtectedPath <> '' then
    if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandFileName(ProtectedPath))) = 0 then
      Exit;
  ProtectedPath := GetEnv('ProgramFiles(x86)');
  if ProtectedPath <> '' then
    if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandFileName(ProtectedPath))) = 0 then
      Exit;
  ProtectedPath := GetEnv('ProgramData');
  if ProtectedPath <> '' then
    if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandFileName(ProtectedPath))) = 0 then
      Exit;
  ProtectedPath := GetEnv('PUBLIC');
  if ProtectedPath <> '' then
    if CompareText(ExpandedPath, RemoveBackslashUnlessRoot(ExpandFileName(ProtectedPath))) = 0 then
      Exit;

  Result := True;
end;

function GetWorkspacePath(Param: string): string;
var
  Candidate: string;
begin
  Candidate := '';
  if RegQueryStringValue(HKCU, 'Software\Neiro', 'Workspace', Candidate) and
     IsSafeWorkspacePath(Candidate) then
    Result := RemoveBackslashUnlessRoot(ExpandFileName(Candidate))
  else
    Result := ExpandConstant('{app}\Neiro-Data');
end;
