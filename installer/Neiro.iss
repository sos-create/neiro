#define MyAppName "Neiro"
#define MyAppVersion "1.1.0"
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
OutputBaseFilename=Neiro-Full-Offline-Setup
Compression=lzma2/ultra64
SolidCompression=yes
DiskSpanning=no
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные ярлыки:"; Flags: unchecked

[Files]
Source: "..\dist\Neiro.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bundle\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: ".cache\*;*.lock"

[Icons]
Name: "{autoprograms}\Neiro"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\Neiro"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Запустить Neiro"; Flags: nowait postinstall skipifsilent
