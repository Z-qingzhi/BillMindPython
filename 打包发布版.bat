@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if errorlevel 1 goto failed

if /i "%~1"=="/?" goto help
if not exist "build.ps1" goto missing_script

echo 正在打包 BillMind，首次运行可能需要下载依赖...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1"
if errorlevel 1 goto failed

if not exist "dist\BillMind-Windows-x64.zip" goto failed
echo(
echo 打包成功："%~dp0dist\BillMind-Windows-x64.zip"
echo 请发送整个 ZIP，解压后打开 BillMind.exe。
pause
exit /b 0

:help
echo 双击本文件打包，生成 dist\BillMind-Windows-x64.zip。
exit /b 0

:missing_script
echo 找不到 build.ps1，请把本 BAT 放在项目根目录。
pause
exit /b 1

:failed
echo(
echo 打包失败，请查看上方错误信息。
pause
exit /b 1
