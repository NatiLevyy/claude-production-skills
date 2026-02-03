# Claude Production Skills Installer
# Windows PowerShell Script

Write-Host "================================" -ForegroundColor Cyan
Write-Host " Claude Production Skills" -ForegroundColor Cyan
Write-Host " Installation Script" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# Get script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$SkillsSource = Join-Path $RepoRoot "skills"
$SkillsDest = Join-Path $env:USERPROFILE ".claude\skills"

# Check if source exists
if (!(Test-Path $SkillsSource)) {
    Write-Host "ERROR: Skills directory not found at: $SkillsSource" -ForegroundColor Red
    Write-Host "Make sure you're running this from the repository root." -ForegroundColor Yellow
    exit 1
}

# Create destination directory
Write-Host "Creating skills directory..." -ForegroundColor Yellow
if (!(Test-Path $SkillsDest)) {
    New-Item -ItemType Directory -Path $SkillsDest -Force | Out-Null
    Write-Host "  Created: $SkillsDest" -ForegroundColor Green
} else {
    Write-Host "  Exists: $SkillsDest" -ForegroundColor Green
}

# Define skills to install
$Skills = @(
    "gsd-orchestration",
    "agent-architect",
    "ml-dl-skills",
    "prompt-master",
    "svg-logo-designer"
)

# Install each skill
Write-Host ""
Write-Host "Installing skills..." -ForegroundColor Yellow

foreach ($Skill in $Skills) {
    $Source = Join-Path $SkillsSource $Skill
    $Dest = Join-Path $SkillsDest $Skill

    if (Test-Path $Source) {
        Write-Host "  Installing $Skill..." -NoNewline

        # Remove existing if present
        if (Test-Path $Dest) {
            Remove-Item -Recurse -Force $Dest
        }

        # Copy skill
        Copy-Item -Path $Source -Destination $Dest -Recurse -Force

        Write-Host " OK" -ForegroundColor Green
    } else {
        Write-Host "  $Skill not found in source, skipping..." -ForegroundColor Yellow
    }
}

# Verify installation
Write-Host ""
Write-Host "Verifying installation..." -ForegroundColor Yellow

$AllOK = $true
foreach ($Skill in $Skills) {
    $SkillMd = Join-Path $SkillsDest "$Skill\SKILL.md"
    if (Test-Path $SkillMd) {
        Write-Host "  $Skill" -NoNewline
        Write-Host " [OK]" -ForegroundColor Green
    } else {
        Write-Host "  $Skill" -NoNewline
        Write-Host " [MISSING]" -ForegroundColor Red
        $AllOK = $false
    }
}

# Summary
Write-Host ""
Write-Host "================================" -ForegroundColor Cyan

if ($AllOK) {
    Write-Host " Installation Complete!" -ForegroundColor Green
    Write-Host "================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Skills installed to: $SkillsDest" -ForegroundColor White
    Write-Host ""
    Write-Host "To verify, open Claude Code and run:" -ForegroundColor Yellow
    Write-Host "  /gsd status" -ForegroundColor White
    Write-Host ""
} else {
    Write-Host " Installation completed with warnings" -ForegroundColor Yellow
    Write-Host "================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Some skills may be missing. Check the source directory." -ForegroundColor Yellow
}
