# Installation Guide

## Prerequisites

- [Claude Code CLI](https://claude.ai/download) installed and authenticated
- Python 3.8+ (for validation scripts)
- Windows 10/11, macOS 10.15+, or Linux

## Quick Install (Recommended)

### Windows (PowerShell)

```powershell
# Clone repository
git clone https://github.com/YOUR_USERNAME/claude-production-skills.git

# Navigate to directory
cd claude-production-skills

# Run installer
.\scripts\install.ps1
```

### macOS/Linux

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/claude-production-skills.git

# Navigate to directory
cd claude-production-skills

# Run installer
chmod +x scripts/install.sh
./scripts/install.sh
```

## Manual Installation

### Step 1: Download

Download or clone the repository to a location of your choice.

### Step 2: Copy Skills

**Windows (PowerShell):**
```powershell
# Create skills directory if it doesn't exist
if (!(Test-Path "$env:USERPROFILE\.claude\skills")) {
    New-Item -ItemType Directory -Path "$env:USERPROFILE\.claude\skills" -Force
}

# Copy all skills
Copy-Item -Path "skills\*" -Destination "$env:USERPROFILE\.claude\skills\" -Recurse -Force
```

**Windows (Command Prompt):**
```cmd
:: Create skills directory
mkdir "%USERPROFILE%\.claude\skills" 2>nul

:: Copy each skill
xcopy /E /I /Y "skills\gsd-orchestration" "%USERPROFILE%\.claude\skills\gsd-orchestration"
xcopy /E /I /Y "skills\agent-architect" "%USERPROFILE%\.claude\skills\agent-architect"
xcopy /E /I /Y "skills\ml-dl-skills" "%USERPROFILE%\.claude\skills\ml-dl-skills"
xcopy /E /I /Y "skills\prompt-master" "%USERPROFILE%\.claude\skills\prompt-master"
xcopy /E /I /Y "skills\svg-logo-designer" "%USERPROFILE%\.claude\skills\svg-logo-designer"
```

**macOS/Linux:**
```bash
# Create skills directory
mkdir -p ~/.claude/skills

# Copy all skills
cp -r skills/* ~/.claude/skills/
```

### Step 3: Verify Installation

Start Claude Code and test:

```bash
# Test GSD
/gsd status

# Test prompt-master
/prompt-master

# Test agent-architect
/agent-architect
```

## Install Individual Skills

If you only want specific skills:

### Windows
```powershell
# Install only gsd-orchestration
xcopy /E /I /Y "skills\gsd-orchestration" "%USERPROFILE%\.claude\skills\gsd-orchestration"

# Install only agent-architect
xcopy /E /I /Y "skills\agent-architect" "%USERPROFILE%\.claude\skills\agent-architect"
```

### macOS/Linux
```bash
# Install only gsd-orchestration
cp -r skills/gsd-orchestration ~/.claude/skills/

# Install only agent-architect
cp -r skills/agent-architect ~/.claude/skills/
```

## Python Dependencies (Optional)

For validation scripts:

```powershell
# Windows
pip install -r requirements.txt

# Or using uv (faster)
uv pip install -r requirements.txt
```

## Verification

Run the validation script to ensure all skills are properly installed:

```powershell
python scripts\validate-all.py
```

Expected output:
```
Checking gsd-orchestration... OK
Checking agent-architect... OK
Checking ml-dl-skills... OK
Checking prompt-master... OK
Checking svg-logo-designer... OK

All skills validated successfully!
```

## Updating Skills

To update to the latest version:

```powershell
# Pull latest changes
cd claude-production-skills
git pull

# Re-run installer
.\scripts\install.ps1
```

## Uninstalling

### Windows
```powershell
# Remove all skills
Remove-Item -Recurse -Force "$env:USERPROFILE\.claude\skills\gsd-orchestration"
Remove-Item -Recurse -Force "$env:USERPROFILE\.claude\skills\agent-architect"
Remove-Item -Recurse -Force "$env:USERPROFILE\.claude\skills\ml-dl-skills"
Remove-Item -Recurse -Force "$env:USERPROFILE\.claude\skills\prompt-master"
Remove-Item -Recurse -Force "$env:USERPROFILE\.claude\skills\svg-logo-designer"
```

### macOS/Linux
```bash
rm -rf ~/.claude/skills/gsd-orchestration
rm -rf ~/.claude/skills/agent-architect
rm -rf ~/.claude/skills/ml-dl-skills
rm -rf ~/.claude/skills/prompt-master
rm -rf ~/.claude/skills/svg-logo-designer
```

## Troubleshooting

### Skills not loading?

1. **Check path**: Skills must be in `~/.claude/skills/` (global) or `.claude/skills/` (project)
2. **Verify YAML**: Each SKILL.md needs proper `---` delimiters
3. **Check Claude Code version**: Run `claude --version`
4. **Restart Claude Code**: Close and reopen after installing

### Windows path issues?

Use backslashes in paths or quote forward slashes:
```powershell
# Correct
xcopy /E /I "skills\gsd-orchestration" "%USERPROFILE%\.claude\skills\gsd-orchestration"

# Also correct
xcopy /E /I "skills/gsd-orchestration" "%USERPROFILE%/.claude/skills/gsd-orchestration"
```

### Hebrew text display issues?

Ensure your terminal supports UTF-8:

**PowerShell:**
```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

**Command Prompt:**
```cmd
chcp 65001
```

### Permission denied?

**Windows:** Run PowerShell as Administrator
**macOS/Linux:** Use `sudo` for system directories

### Python script errors?

Ensure Python 3.8+ is installed:
```bash
python --version
```

If using multiple Python versions:
```bash
python3 scripts/validate-all.py
```

## Support

- **Issues**: [GitHub Issues](https://github.com/YOUR_USERNAME/claude-production-skills/issues)
- **Documentation**: See [docs/](.) directory
