<#
.SYNOPSIS
Builds a lightweight native Windows launcher executable (GenshinQuestVoiceOver.exe)
with the app icon baked in. Launches the GUI directly from .venv (equivalent to
`uv run --no-sync`) with no flashing console window, so GPU ONNX Runtime wheels
are preserved and any git pull takes effect immediately without rebuilding.
#>

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$iconPath = Join-Path $repoRoot "assets\logo\logo.ico"
$outExe = Join-Path $repoRoot "GenshinQuestVoiceOver.exe"
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path $csc)) {
    throw "Windows .NET C# compiler not found at $csc"
}

$source = @"
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Launcher {
    [STAThread]
    static int Main(string[] args) {
        string repoRoot = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string guiPy = Path.Combine(repoRoot, "gui.py");
        if (!File.Exists(guiPy)) {
            MessageBox.Show(
                "Could not find gui.py in:\n" + repoRoot,
                "Genshin Quest Voice-Over",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }

        string venvPythonW = Path.Combine(repoRoot, ".venv", "Scripts", "pythonw.exe");
        string venvPython = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");

        var psi = new ProcessStartInfo();
        psi.WorkingDirectory = repoRoot;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;

        if (File.Exists(venvPythonW)) {
            // Direct .venv launch: zero console window and never triggers uv sync (keeps onnxruntime-gpu intact)
            psi.FileName = venvPythonW;
            psi.Arguments = "\"gui.py\"";
        } else if (File.Exists(venvPython)) {
            psi.FileName = venvPython;
            psi.Arguments = "\"gui.py\"";
        } else {
            // Fallback to uv with --no-sync
            psi.FileName = "uv";
            psi.Arguments = "run --no-sync python \"gui.py\"";
        }

        try {
            Process.Start(psi);
            return 0;
        } catch (Exception ex) {
            MessageBox.Show(
                "Failed to launch Genshin Quest Voice-Over:\n" + ex.Message +
                "\n\nMake sure you ran `uv sync` in:\n" + repoRoot,
                "Genshin Quest Voice-Over",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }
    }
}
"@

$tmpCs = Join-Path $env:TEMP "gqvo_launcher_$([guid]::NewGuid().ToString('N')).cs"
try {
    Set-Content -Path $tmpCs -Value $source -Encoding UTF8
    $cscArgs = @(
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/reference:System.Windows.Forms.dll",
        "/out:$outExe"
    )
    if (Test-Path $iconPath) {
        $cscArgs += "/win32icon:$iconPath"
    }
    $cscArgs += $tmpCs

    & $csc @cscArgs
    if ($LASTEXITCODE -ne 0) {
        throw "csc.exe failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built launcher: $outExe ($([math]::Round((Get-Item $outExe).Length / 1KB, 1)) KB)"
} finally {
    if (Test-Path $tmpCs) {
        Remove-Item $tmpCs -Force -ErrorAction SilentlyContinue
    }
}
