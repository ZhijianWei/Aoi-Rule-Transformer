param(
    [switch]$SkipInstall,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PyInstallerExe = Join-Path $ProjectRoot ".venv\Scripts\pyinstaller.exe"
$Version = "3.1.0"
$ExeName = -join (@(0x77E2, 0x91CF, 0x8303, 0x56F4, 0x89C4, 0x5219, 0x4FEE, 0x6539, 0x5DE5, 0x5177) | ForEach-Object { [char]$_ })
$ExeName = "${ExeName}${Version}"
$DistDir = Join-Path $ProjectRoot "dist"
$ReleaseDir = Join-Path $ProjectRoot "release_v$Version"
$WorkDir = Join-Path $ProjectRoot "build_artifacts\pyinstaller"
$SpecDir = Join-Path $ProjectRoot "build_artifacts"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    & "C:\Python314\python.exe" -m venv (Join-Path $ProjectRoot ".venv")
}

if (-not $SkipInstall) {
    & $PythonExe -m pip install --disable-pip-version-check -r (Join-Path $ProjectRoot "requirements.txt")
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"
if (-not $SkipTests) {
    & $PythonExe -m unittest discover -s (Join-Path $ProjectRoot "tests") -v
    if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
}

& $PyInstallerExe `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name $ExeName `
    --paths (Join-Path $ProjectRoot "src") `
    --paths $ProjectRoot `
    --collect-all pyproj `
    --collect-all shapely `
    --hidden-import tkinter `
    --hidden-import scripts.procurement_aoi_min_cover `
    --distpath $DistDir `
    --workpath $WorkDir `
    --specpath $SpecDir `
    (Join-Path $ProjectRoot "run_vector_tool.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

$ExePath = Join-Path $DistDir "$ExeName.exe"
$Diagnostics = Join-Path $DistDir "exe_self_test.json"
$Process = Start-Process -FilePath $ExePath -ArgumentList @("--self-test", "--diagnostics-file", $Diagnostics) -WindowStyle Hidden -Wait -PassThru
if ($Process.ExitCode -ne 0) { throw "Packaged EXE self-test failed with exit code $($Process.ExitCode)" }
$SelfTest = Get-Content -LiteralPath $Diagnostics -Raw | ConvertFrom-Json
if (-not $SelfTest.ok) { throw "Packaged EXE self-test returned ok=false" }

$Hash = (Get-FileHash -LiteralPath $ExePath -Algorithm SHA256).Hash
Set-Content -LiteralPath (Join-Path $DistDir "SHA256.txt") -Value "$Hash  $ExeName.exe" -Encoding UTF8
New-Item -ItemType Directory -Path $ReleaseDir -Force | Out-Null
Copy-Item -LiteralPath $ExePath -Destination (Join-Path $ReleaseDir "$ExeName.exe") -Force
Copy-Item -LiteralPath (Join-Path $DistDir "SHA256.txt") -Destination (Join-Path $ReleaseDir "SHA256.txt") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.md") -Destination (Join-Path $ReleaseDir "README.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.zh-CN.md") -Destination (Join-Path $ReleaseDir "README.zh-CN.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "BACKEND_ALGORITHM.md") -Destination (Join-Path $ReleaseDir "BACKEND_ALGORITHM.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "docs\ALGORITHM.zh-CN.md") -Destination (Join-Path $ReleaseDir "ALGORITHM.zh-CN.md") -Force

$SourceStage = Join-Path $ProjectRoot "build_artifacts\backend_source_v$Version"
New-Item -ItemType Directory -Path (Join-Path $SourceStage "src\vector_rule_tool") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $SourceStage "tests") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $SourceStage "scripts") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $SourceStage "docs") -Force | Out-Null
Copy-Item -Path (Join-Path $ProjectRoot "src\vector_rule_tool\*.py") -Destination (Join-Path $SourceStage "src\vector_rule_tool") -Force
Copy-Item -Path (Join-Path $ProjectRoot "tests\*.py") -Destination (Join-Path $SourceStage "tests") -Force
Copy-Item -Path (Join-Path $ProjectRoot "scripts\*.py") -Destination (Join-Path $SourceStage "scripts") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "run_vector_tool.py") -Destination (Join-Path $SourceStage "run_vector_tool.py") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "requirements.txt") -Destination (Join-Path $SourceStage "requirements.txt") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "build.ps1") -Destination (Join-Path $SourceStage "build.ps1") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.md") -Destination (Join-Path $SourceStage "README.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.zh-CN.md") -Destination (Join-Path $SourceStage "README.zh-CN.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "BACKEND_ALGORITHM.md") -Destination (Join-Path $SourceStage "BACKEND_ALGORITHM.md") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "docs\ALGORITHM.zh-CN.md") -Destination (Join-Path $SourceStage "docs\ALGORITHM.zh-CN.md") -Force
Compress-Archive -Path (Join-Path $SourceStage "*") -DestinationPath (Join-Path $ReleaseDir "backend_source_v$Version.zip") -Force

$Visualization = Join-Path $ProjectRoot "v30_rule_validation\v30_rule_validation_overview.png"
if (Test-Path -LiteralPath $Visualization) {
    Copy-Item -LiteralPath $Visualization -Destination (Join-Path $ReleaseDir "v30_rule_validation_overview.png") -Force
}
$ValidationJson = Join-Path $ProjectRoot "v30_rule_validation\latest_rules_validation.json"
if (Test-Path -LiteralPath $ValidationJson) {
    Copy-Item -LiteralPath $ValidationJson -Destination (Join-Path $ReleaseDir "latest_rules_validation.json") -Force
}
$RuleValidationRoot = Join-Path $ProjectRoot "v30_rule_validation"
$RuleOutputFolders = @(
    (Join-Path $RuleValidationRoot "5km_25km2"),
    (Join-Path $RuleValidationRoot "3km_25km2"),
    (Join-Path $RuleValidationRoot "300km2_only")
)
if (-not ($RuleOutputFolders | Where-Object { -not (Test-Path -LiteralPath $_) })) {
    Compress-Archive `
        -Path $RuleOutputFolders `
        -DestinationPath (Join-Path $ReleaseDir "rule_test_outputs.zip") `
        -Force
}
$HashTargets = @(
    "$ExeName.exe",
    "backend_source_v$Version.zip",
    "latest_rules_validation.json",
    "v30_rule_validation_overview.png",
    "rule_test_outputs.zip"
)
$HashLines = foreach ($TargetName in $HashTargets) {
    $TargetPath = Join-Path $ReleaseDir $TargetName
    if (Test-Path -LiteralPath $TargetPath) {
        $TargetHash = (
            Get-FileHash -LiteralPath $TargetPath -Algorithm SHA256
        ).Hash
        "$TargetHash  $TargetName"
    }
}
Set-Content -LiteralPath (Join-Path $ReleaseDir "SHA256.txt") -Value $HashLines -Encoding UTF8
Copy-Item -LiteralPath (Join-Path $ReleaseDir "SHA256.txt") -Destination (Join-Path $DistDir "SHA256.txt") -Force
Write-Host "Build complete: $ExePath"
Write-Host "Release: $ReleaseDir"
Write-Host "SHA256: $Hash"
