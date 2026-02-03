#!/usr/bin/env node

const fs = require('fs');
const path = require('path');
const os = require('os');

const SKILLS = [
  'gsd-orchestration',
  'agent-architect',
  'ml-dl-skills',
  'prompt-master',
  'svg-logo-designer'
];

const colors = {
  reset: '\x1b[0m',
  bright: '\x1b[1m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  cyan: '\x1b[36m',
  red: '\x1b[31m'
};

function log(message, color = '') {
  console.log(`${color}${message}${colors.reset}`);
}

function copyRecursive(src, dest) {
  const stats = fs.statSync(src);

  if (stats.isDirectory()) {
    if (!fs.existsSync(dest)) {
      fs.mkdirSync(dest, { recursive: true });
    }

    const files = fs.readdirSync(src);
    for (const file of files) {
      // Skip unwanted files
      if (file === '__pycache__' || file === 'desktop.ini' || file === '.DS_Store') {
        continue;
      }
      copyRecursive(path.join(src, file), path.join(dest, file));
    }
  } else {
    fs.copyFileSync(src, dest);
  }
}

function main() {
  log('\n========================================', colors.cyan);
  log('  Claude Production Skills Installer', colors.cyan + colors.bright);
  log('========================================\n', colors.cyan);

  // Determine skills directory
  const homeDir = os.homedir();
  const skillsDir = path.join(homeDir, '.claude', 'skills');

  log(`Target directory: ${skillsDir}\n`, colors.yellow);

  // Create skills directory if it doesn't exist
  if (!fs.existsSync(skillsDir)) {
    fs.mkdirSync(skillsDir, { recursive: true });
    log('Created .claude/skills directory', colors.green);
  }

  // Find source skills directory
  const sourceDir = path.join(__dirname, '..', 'skills');

  if (!fs.existsSync(sourceDir)) {
    log('Error: Skills source directory not found!', colors.red);
    log('Make sure you are running from the package directory.', colors.red);
    process.exit(1);
  }

  // Install each skill
  log('Installing skills...\n', colors.yellow);

  let installed = 0;
  let skipped = 0;

  for (const skill of SKILLS) {
    const srcPath = path.join(sourceDir, skill);
    const destPath = path.join(skillsDir, skill);

    if (!fs.existsSync(srcPath)) {
      log(`  [SKIP] ${skill} - not found in source`, colors.yellow);
      skipped++;
      continue;
    }

    try {
      // Remove existing if present
      if (fs.existsSync(destPath)) {
        fs.rmSync(destPath, { recursive: true, force: true });
      }

      // Copy skill
      copyRecursive(srcPath, destPath);
      log(`  [OK] ${skill}`, colors.green);
      installed++;
    } catch (err) {
      log(`  [ERROR] ${skill}: ${err.message}`, colors.red);
    }
  }

  // Summary
  log('\n========================================', colors.cyan);
  log('  Installation Complete!', colors.green + colors.bright);
  log('========================================\n', colors.cyan);

  log(`Installed: ${installed} skills`, colors.green);
  if (skipped > 0) {
    log(`Skipped: ${skipped} skills`, colors.yellow);
  }

  log(`\nSkills installed to: ${skillsDir}`, colors.bright);

  log('\nTo verify, open Claude Code and run:', colors.yellow);
  log('  /gsd status\n', colors.bright);

  log('Documentation: https://github.com/NatiLevyy/claude-production-skills\n', colors.cyan);
}

main();
