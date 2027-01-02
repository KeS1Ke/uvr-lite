; uvr-lite 离线安装包（Inno Setup 7）
; 打包：scripts/build_installer.py 准备 _bundle（代码快照+内置 Python+CPU torch+默认模型）后调 ISCC 编译
; 设计：
;   - 安装 = 纯离线文件复制（app 代码 / python 绿色 Python+依赖 / torch_cpu /
;     models 默认模型权重），Inno 原生进度与取消（Inno 6+ 支持 >2GB 安装包）
;   - CUDA 推理引擎不在安装向导中下载：安装后可在应用内「设置 → 推理引擎」随时按需安装/卸载
;     （复用多段并发 + 断点续传 + SHA-256 校验下载器）
;   - 推理引擎（CPU/CUDA）由应用内选择（torch.ini），未加载 torch 时即时切换，否则重启生效
;   - 覆盖升级（含 GitHub 静默覆盖更新）：只刷新 app / python / torch_cpu，完整保留
;     torch_cuda / models（含 custom/ 与 custom_models.json）/ logs / torch.ini
;   - 快捷方式：桌面 + 开始菜单（♪），指向 pythonw -m uvr_lite.ui
;   - 卸载：控制面板/卸载器，删除快捷方式 + 注册表（含 QSettings 残留）+ 程序与运行产物（保留 logs）

#ifndef MyAppVersion
  #define MyAppVersion "0.3.0"
#endif
#ifndef BundleDir
  #define BundleDir "..\dist\_bundle"
#endif

[Setup]
AppId={{5A3B9C41-7E2D-4F8A-B6C1-9D0E4F2A8C37}
AppName=uvr-lite
AppVersion={#MyAppVersion}
AppVerName=uvr-lite {#MyAppVersion}
AppPublisher=KeS1Ke
DefaultDirName={userpf}\uvr-lite
DefaultGroupName=uvr-lite
; Inno 7 的 DisableDirPage 默认值从 no 改为 auto：检测到同 AppId 已安装
; （升级/重装）会隐藏目录选择页。显式 no 保证每次安装都可选位置。
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=uvr-lite-setup_v{#MyAppVersion}
SetupIconFile=..\uvr_lite\ui\resources\uvr-lite.ico
UninstallDisplayIcon={app}\app\uvr_lite\ui\resources\uvr-lite.ico
UninstallDisplayName={cm:UninstallDisplayName}
; lzma2/max（8MB 字典）替代 ultra64（64MB）：解压快 2-3 倍，包体积仅 +3%。
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
WizardImageFile=assets\wizard-banner.bmp
WizardSmallImageFile=assets\wizard-small.bmp
WizardImageStretch=yes
ShowLanguageDialog=yes
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=yes
VersionInfoVersion={#MyAppVersion}.0
VersionInfoProductName=uvr-lite
VersionInfoProductVersion={#MyAppVersion}
VersionInfoCompany=KeS1Ke
VersionInfoDescription=uvr-lite Installer

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
chinesesimplified.UninstallDisplayName=uvr-lite（人声/伴奏分离）
english.UninstallDisplayName=uvr-lite (Vocal/Instrumental Separation)
chinesesimplified.UninstallIconName=卸载 uvr-lite
english.UninstallIconName=Uninstall uvr-lite

; 运行日志目录：UI 出错时写 {app}\logs\uvr-lite.log（本地排错用，非遥测）。
; uninsneveruninstall：卸载保留该目录——用户报障时要带旧日志，卸载不该先抹掉
; 排错线索（日志体积由应用的 RotatingFileHandler 兜底，不会无限增长）。
[Dirs]
Name: "{app}\logs"; Flags: uninsneveruninstall

; 覆盖升级前只清理程序代码、内置 Python 与 CPU 引擎，保留用户已安装的
; CUDA 引擎（torch_cuda）、模型（含 custom/ 与 custom_models.json）、logs 与 torch.ini。
[InstallDelete]
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\torch_cpu"

[Files]
; 代码快照（uvr_lite + msst + pyproject.toml + README + LICENSE）→ {app}\app
Source: "{#BundleDir}\app\*"; DestDir: "{app}\app"; Flags: recursesubdirs createallsubdirs ignoreversion
; 内置绿色 Python + 全部依赖 → {app}\python
Source: "{#BundleDir}\python\*"; DestDir: "{app}\python"; Flags: recursesubdirs createallsubdirs ignoreversion
; CPU torch（应用内选择，启动时切换）→ torch_cpu/
Source: "{#BundleDir}\torch_cpu\*"; DestDir: "{app}\torch_cpu"; Flags: recursesubdirs createallsubdirs ignoreversion
; 模型权重 → {app}\models（*.verified 是本机校验缓存，不进安装包；onlyifdoesntexist 保证覆盖更新不重写已有模型）
Source: "{#BundleDir}\models\*"; DestDir: "{app}\models"; Excludes: "*.verified"; Flags: recursesubdirs createallsubdirs onlyifdoesntexist ignoreversion

; 卸载清理：删掉运行时生成的 __pycache__、torch.ini、应用内补装的 CUDA 引擎与按需下载模型（保留 logs）
[UninstallDelete]
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\torch_cpu"
Type: filesandordirs; Name: "{app}\torch_cuda"
Type: filesandordirs; Name: "{app}\torch_cuda.partial"
Type: files; Name: "{app}\torch.ini"
Type: filesandordirs; Name: "{app}\models"

; 快捷方式：桌面 + 开始菜单（♪），WorkingDir=app 使 -m uvr_lite.ui 命中快照代码
[Icons]
Name: "{autodesktop}\uvr-lite"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m uvr_lite.ui --model-dir ""{app}\models"""; WorkingDir: "{app}\app"; IconFilename: "{app}\app\uvr_lite\ui\resources\uvr-lite.ico"
Name: "{autoprograms}\uvr-lite\uvr-lite"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m uvr_lite.ui --model-dir ""{app}\models"""; WorkingDir: "{app}\app"; IconFilename: "{app}\app\uvr_lite\ui\resources\uvr-lite.ico"
Name: "{autoprograms}\uvr-lite\{cm:UninstallIconName}"; Filename: "{uninstallexe}"

; 完成页"运行 uvr-lite"复选框（默认勾选，安装后立即启动界面）
[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m uvr_lite.ui --model-dir ""{app}\models"""; WorkingDir: "{app}\app"; Flags: nowait postinstall skipifsilent; Description: "{cm:LaunchProgram,uvr-lite}"
; 静默覆盖更新（/SILENT /RESTART）完成后自动重启界面
Filename: "{app}\python\pythonw.exe"; Parameters: "-m uvr_lite.ui --model-dir ""{app}\models"""; WorkingDir: "{app}\app"; Flags: nowait skipifnotsilent; Check: HasRestartParam

[Code]
function HasRestartParam: Boolean;
var
  I: Integer;
  P: String;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    P := UpperCase(ParamStr(I));
    if (P = '/RESTART') or (P = '/RESTART=1') then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    // 首次安装将安装向导所选语言写入 QSettings（HKCU\Software\uvr-lite\uvr-lite\language），
    // 使应用首次启动直接沿用安装语言；覆盖升级时不覆盖用户已有的手动选择。
    if not RegValueExists(HKCU, 'Software\uvr-lite\uvr-lite', 'language') then
    begin
      if ActiveLanguage = 'english' then
        RegWriteStringValue(HKCU, 'Software\uvr-lite\uvr-lite', 'language', 'en')
      else
        RegWriteStringValue(HKCU, 'Software\uvr-lite\uvr-lite', 'language', 'zh');
    end;
  end;
end;

// 卸载：清理 QSettings 残留（UI 参数记忆存于注册表）
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RegDeleteKeyIncludingSubkeys(HKCU, 'Software\uvr-lite');
end;
