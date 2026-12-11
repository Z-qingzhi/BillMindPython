param([string]$Python = '')

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not $Python) {
        $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $Python)) {
            python -m venv .venv
            if ($LASTEXITCODE) { throw 'Could not create the build environment.' }
        }
    }
    & $Python -c "import platform,struct; assert platform.machine().upper() in ('AMD64','X86_64') and struct.calcsize('P') == 8, 'Windows x64 Python is required'"
    if ($LASTEXITCODE) { throw 'Windows x64 Python is required.' }
    & $Python -m pip install -r requirements-build.txt
    if ($LASTEXITCODE) { throw 'Could not install build dependencies.' }
    & $Python -m unittest discover -s tests
    if ($LASTEXITCODE) { throw 'Tests failed.' }
    & $Python -c "from ocr import load_accounts; load_accounts()"
    if ($LASTEXITCODE) { throw 'The original OCR presets are missing or invalid.' }
    & $Python -m PyInstaller --noconfirm --clean --onefile --windowed --noupx --name BillMind --distpath '.\build\release\BillMind' --collect-all rapidocr_onnxruntime --collect-all onnxruntime --add-data '../BillMind/private/ocr-accounts.json:private' app.py
    if ($LASTEXITCODE) { throw 'PyInstaller build failed.' }
    Copy-Item -LiteralPath '.\README.md' -Destination '.\build\release\BillMind\README.md' -Force
    New-Item -ItemType Directory -Path '.\dist' -Force | Out-Null
    for ($Attempt = 1; $Attempt -le 5; $Attempt++) {
        & $Python -m zipfile -c '.\dist\BillMind-Windows-x64.tmp' '.\build\release\BillMind'
        if (-not $LASTEXITCODE) { break }
        if ($Attempt -eq 5) { throw 'Could not create the distribution ZIP.' }
        Start-Sleep -Seconds 2
    }
    Move-Item -LiteralPath '.\dist\BillMind-Windows-x64.tmp' -Destination '.\dist\BillMind-Windows-x64.zip' -Force
    Get-Item -LiteralPath '.\dist\BillMind-Windows-x64.zip' | Select-Object FullName, Length
} finally {
    Pop-Location
}
