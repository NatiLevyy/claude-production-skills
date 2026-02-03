#!/usr/bin/env python3
"""
State Consistency Checker

Validates GSD project state consistency:
- All phase directories match ROADMAP.md
- STATE.md is up-to-date
- No orphaned files
- Git commits follow conventions
- File sizes within limits
"""

import sys
import re
from pathlib import Path
from typing import List, Dict, Set
from datetime import datetime


class StateChecker:
    def __init__(self, gsd_dir: Path):
        self.gsd_dir = gsd_dir
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []

    def check(self) -> bool:
        """Run all consistency checks."""
        self._check_required_files()
        self._check_file_sizes()
        self._check_phase_consistency()
        self._check_state_validity()
        self._check_orphaned_files()

        return len(self.errors) == 0

    def _check_required_files(self):
        """Ensure all required files exist."""
        required = ['PROJECT.md', 'ROADMAP.md', 'STATE.md']

        for file in required:
            filepath = self.gsd_dir / file
            if not filepath.exists():
                self.errors.append(f"Missing required file: {file}")

    def _check_file_sizes(self):
        """Check files are within recommended size limits."""
        size_limits = {
            'PROJECT.md': (500, 300),      # (max, target)
            'REQUIREMENTS.md': (1000, 800),
            'ROADMAP.md': (500, 400),
            'STATE.md': (200, 150),
        }

        for file, (max_lines, target_lines) in size_limits.items():
            filepath = self.gsd_dir / file

            if not filepath.exists():
                if file != 'REQUIREMENTS.md':  # REQUIREMENTS.md is optional
                    continue

            lines = len(filepath.read_text(encoding='utf-8').splitlines())

            if lines > max_lines:
                self.errors.append(
                    f"{file} too large: {lines} lines (max: {max_lines})"
                )
            elif lines > target_lines:
                self.warnings.append(
                    f"{file} approaching limit: {lines} lines (target: {target_lines})"
                )

    def _check_phase_consistency(self):
        """Check phases in ROADMAP match phase directories."""
        roadmap_file = self.gsd_dir / 'ROADMAP.md'

        if not roadmap_file.exists():
            return  # Already reported as error

        roadmap = roadmap_file.read_text(encoding='utf-8')

        # Extract phase numbers from ROADMAP
        roadmap_phases = set(re.findall(r'## Phase (\d+):', roadmap))

        # Extract phase numbers from directories
        phases_dir = self.gsd_dir / 'phases'
        if phases_dir.exists():
            dir_phases = {
                p.name.replace('phase-', '')
                for p in phases_dir.iterdir()
                if p.is_dir() and p.name.startswith('phase-')
            }
        else:
            dir_phases = set()

        # Check for mismatches
        only_in_roadmap = roadmap_phases - dir_phases
        only_in_dirs = dir_phases - roadmap_phases

        if only_in_roadmap:
            self.info.append(
                f"Phases in ROADMAP without directories: {sorted(only_in_roadmap)}"
            )

        if only_in_dirs:
            self.warnings.append(
                f"Phase directories without ROADMAP entries: {sorted(only_in_dirs)}"
            )

        # Check each phase directory structure
        if phases_dir.exists():
            for phase_dir in sorted(phases_dir.iterdir()):
                if not phase_dir.is_dir():
                    continue

                self._check_phase_dir(phase_dir)

    def _check_phase_dir(self, phase_dir: Path):
        """Check structure of a single phase directory."""
        phase_num = phase_dir.name.replace('phase-', '')

        # Check for PLAN files
        plan_files = list(phase_dir.glob('PLAN-*.md'))

        if not plan_files and (phase_dir / 'CONTEXT.md').exists():
            # Has CONTEXT but no PLAN - phase discussed but not planned
            self.info.append(
                f"Phase {phase_num}: Discussed but not planned yet"
            )

        if plan_files:
            # Check plan numbering is sequential
            plan_nums = sorted([
                int(p.stem.split('-')[1])
                for p in plan_files
            ])

            expected = list(range(1, len(plan_files) + 1))
            if plan_nums != expected:
                self.warnings.append(
                    f"Phase {phase_num}: Plan numbering not sequential. "
                    f"Found: {plan_nums}, Expected: {expected}"
                )

            # Check PLAN file sizes
            for plan in plan_files:
                lines = len(plan.read_text(encoding='utf-8').splitlines())
                if lines > 200:
                    self.errors.append(
                        f"Phase {phase_num}/{plan.name}: Too large ({lines} lines, max: 200)"
                    )

        # Check for SUMMARY without PLAN (incomplete phase)
        if (phase_dir / 'SUMMARY.md').exists() and not plan_files:
            self.errors.append(
                f"Phase {phase_num}: Has SUMMARY but no PLAN files - inconsistent state"
            )

    def _check_state_validity(self):
        """Validate STATE.md contents."""
        state_file = self.gsd_dir / 'STATE.md'

        if not state_file.exists():
            return  # Already reported as error

        content = state_file.read_text(encoding='utf-8')

        # Check for required sections
        required_sections = [
            'Current Position',
            'Completed',
            'Blockers',
            'Key Decisions'
        ]

        for section in required_sections:
            if f"## {section}" not in content:
                self.warnings.append(
                    f"STATE.md missing section: ## {section}"
                )

        # Extract current phase
        phase_match = re.search(r'\*\*Phase:\*\* (\d+)', content)
        if phase_match:
            current_phase = phase_match.group(1)

            # Check if this phase exists in ROADMAP
            roadmap = (self.gsd_dir / 'ROADMAP.md').read_text(encoding='utf-8')
            if f"## Phase {current_phase}:" not in roadmap:
                self.errors.append(
                    f"STATE.md references Phase {current_phase} which doesn't exist in ROADMAP"
                )
        else:
            self.warnings.append("STATE.md doesn't specify current phase")

        # Check for next action
        if "**Next Action:**" not in content and "**Next action:**" not in content:
            self.warnings.append("STATE.md should specify next action")

    def _check_orphaned_files(self):
        """Check for unexpected files in .gsd/ directory."""
        expected_files = {
            'PROJECT.md',
            'REQUIREMENTS.md',
            'ROADMAP.md',
            'STATE.md'
        }

        expected_dirs = {'phases'}

        for item in self.gsd_dir.iterdir():
            if item.name.startswith('.'):
                continue  # Ignore hidden files

            if item.is_file() and item.name not in expected_files:
                self.warnings.append(
                    f"Unexpected file in .gsd/: {item.name}"
                )

            if item.is_dir() and item.name not in expected_dirs:
                self.warnings.append(
                    f"Unexpected directory in .gsd/: {item.name}"
                )

    def print_results(self):
        """Print check results."""
        print("=" * 60)
        print("GSD State Consistency Check")
        print("=" * 60)

        if self.errors:
            print("\n✗ ERRORS:\n")
            for error in self.errors:
                print(f"  • {error}")

        if self.warnings:
            print("\n⚠ WARNINGS:\n")
            for warning in self.warnings:
                print(f"  • {warning}")

        if self.info:
            print("\nℹ INFO:\n")
            for info in self.info:
                print(f"  • {info}")

        print("\n" + "=" * 60)

        if not self.errors and not self.warnings:
            print("✓ All checks passed!")
        elif not self.errors:
            print("⚠ Checks passed with warnings")
        else:
            print("✗ Checks failed - fix errors above")

        print("=" * 60)


def check_git_commits(project_dir: Path) -> List[str]:
    """Check if git commits follow conventional format."""
    import subprocess

    warnings = []

    try:
        # Get recent commits
        result = subprocess.run(
            ['git', 'log', '--oneline', '-20', '--grep', 'phase-'],
            cwd=project_dir,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            return ["Git repository not found or error accessing git"]

        commits = result.stdout.strip().split('\n')

        # Check format: type(phase-N): message
        pattern = r'^[a-f0-9]+ (feat|fix|docs|refactor|test|chore)\(phase-\d+\):'

        non_conforming = []
        for commit in commits:
            if commit and not re.match(pattern, commit):
                non_conforming.append(commit[:60])

        if non_conforming:
            warnings.append(
                f"Found {len(non_conforming)} commits not following "
                "conventional format (type(phase-N): message):"
            )
            for commit in non_conforming[:5]:  # Show first 5
                warnings.append(f"    {commit}")

    except FileNotFoundError:
        warnings.append("Git not found - skipping commit check")

    return warnings


def generate_report(gsd_dir: Path):
    """Generate comprehensive status report."""
    print("\n" + "=" * 60)
    print("GSD PROJECT REPORT")
    print("=" * 60)

    # Project name
    project_file = gsd_dir / 'PROJECT.md'
    if project_file.exists():
        content = project_file.read_text(encoding='utf-8')
        name_match = re.search(r'^# (.+)$', content, re.MULTILINE)
        if name_match:
            print(f"\nProject: {name_match.group(1)}")

    # Phase count
    phases_dir = gsd_dir / 'phases'
    if phases_dir.exists():
        phase_count = len([
            p for p in phases_dir.iterdir()
            if p.is_dir() and p.name.startswith('phase-')
        ])
        print(f"Total Phases: {phase_count}")

        # Completed phases
        completed = len([
            p for p in phases_dir.iterdir()
            if (p / 'SUMMARY.md').exists()
        ])
        print(f"Completed: {completed}/{phase_count}")

    # File count
    total_files = sum(1 for _ in gsd_dir.rglob('*.md'))
    print(f"Total Files: {total_files}")

    # Total size
    total_lines = sum(
        len(f.read_text(encoding='utf-8').splitlines())
        for f in gsd_dir.rglob('*.md')
    )
    print(f"Total Lines: {total_lines:,}")

    print("=" * 60 + "\n")


def main():
    """Main function."""
    if len(sys.argv) > 1:
        gsd_path = Path(sys.argv[1])
    else:
        # Look for .gsd in current directory
        gsd_path = Path.cwd() / '.gsd'

    if not gsd_path.exists():
        print(f"Error: .gsd directory not found at {gsd_path}")
        print("\nUsage: python check_state.py [path-to-.gsd-dir]")
        sys.exit(1)

    if not gsd_path.is_dir():
        print(f"Error: {gsd_path} is not a directory")
        sys.exit(1)

    # Generate report
    generate_report(gsd_path)

    # Run consistency checks
    checker = StateChecker(gsd_path)
    is_valid = checker.check()
    checker.print_results()

    # Check git commits
    print("\n" + "=" * 60)
    print("Git Commit Format Check")
    print("=" * 60 + "\n")

    git_warnings = check_git_commits(gsd_path.parent)
    if git_warnings:
        for warning in git_warnings:
            print(f"⚠ {warning}")
    else:
        print("✓ All recent commits follow conventional format")

    print()

    # Exit code
    sys.exit(0 if is_valid else 1)


if __name__ == "__main__":
    main()
