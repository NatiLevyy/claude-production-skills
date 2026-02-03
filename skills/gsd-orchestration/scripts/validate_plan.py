#!/usr/bin/env python3
"""
Plan Validation Script

Validates PLAN-X.md files to ensure they meet GSD standards:
- XML format is valid
- All required fields present
- Tasks are atomic (< 200 lines)
- Verification commands are specific
- No circular dependencies
"""

import sys
import re
from pathlib import Path
from typing import List, Dict, Optional
import xml.etree.ElementTree as ET


class PlanValidator:
    def __init__(self, plan_file: Path):
        self.plan_file = plan_file
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.task_xml: Optional[str] = None

    def validate(self) -> bool:
        """Run all validations. Returns True if valid."""
        self._check_file_size()
        self._extract_xml()

        if self.task_xml:
            self._validate_xml_structure()
            self._check_required_fields()
            self._validate_verification()
            self._check_atomicity()

        return len(self.errors) == 0

    def _check_file_size(self):
        """Check file is not too large."""
        lines = len(self.plan_file.read_text(encoding='utf-8').splitlines())

        if lines > 200:
            self.errors.append(
                f"Plan too large: {lines} lines (max: 200). "
                "This task is too complex - consider splitting it."
            )
        elif lines > 150:
            self.warnings.append(
                f"Plan approaching max size: {lines} lines (recommended: <150)"
            )

    def _extract_xml(self):
        """Extract XML task definition from markdown."""
        content = self.plan_file.read_text(encoding='utf-8')

        # Look for XML code block
        xml_pattern = r'```xml\s*\n(.*?)\n```'
        matches = re.findall(xml_pattern, content, re.DOTALL)

        if not matches:
            self.errors.append("No XML task definition found in plan")
            return

        if len(matches) > 1:
            self.warnings.append(f"Multiple XML blocks found ({len(matches)}), using first")

        self.task_xml = matches[0]

    def _validate_xml_structure(self):
        """Validate XML is well-formed."""
        try:
            ET.fromstring(f"<root>{self.task_xml}</root>")
        except ET.ParseError as e:
            self.errors.append(f"Invalid XML structure: {e}")

    def _check_required_fields(self):
        """Check all required fields are present."""
        required_fields = ['name', 'files', 'action', 'verify', 'expected']

        for field in required_fields:
            if f"<{field}>" not in self.task_xml:
                self.errors.append(f"Missing required field: <{field}>")

        # Check for task type
        if 'type=' not in self.task_xml:
            self.warnings.append("No task type specified (auto/human-verify/research)")

    def _validate_verification(self):
        """Check verification is specific."""
        verify_match = re.search(r'<verify>(.*?)</verify>', self.task_xml, re.DOTALL)
        expected_match = re.search(r'<expected>(.*?)</expected>', self.task_xml, re.DOTALL)

        if verify_match:
            verify_text = verify_match.group(1).strip()

            # Check for vague verification
            vague_patterns = [
                'test it',
                'check manually',
                'verify it works',
                'make sure',
                'ensure it'
            ]

            if any(pattern in verify_text.lower() for pattern in vague_patterns):
                self.warnings.append(
                    "Verification command is vague. "
                    "Use specific commands (e.g., 'curl ...', 'pytest ...', 'npm test')"
                )

            # Check for actual command
            if not any(cmd in verify_text for cmd in ['curl', 'pytest', 'npm', 'python', 'bash', 'psql']):
                self.warnings.append(
                    "Verification should include specific command to run"
                )

        if expected_match:
            expected_text = expected_match.group(1).strip()

            if len(expected_text) < 10:
                self.warnings.append(
                    "Expected result is too brief. Be specific about what should happen."
                )

    def _check_atomicity(self):
        """Check if task is atomic."""
        action_match = re.search(r'<action>(.*?)</action>', self.task_xml, re.DOTALL)

        if action_match:
            action_text = action_match.group(1)

            # Count steps/bullets
            steps = len(re.findall(r'^\s*[-*\d.]', action_text, re.MULTILINE))

            if steps > 10:
                self.errors.append(
                    f"Task has {steps} steps - too complex. "
                    "Split into multiple tasks (aim for 3-5 steps max)."
                )
            elif steps > 7:
                self.warnings.append(
                    f"Task has {steps} steps - consider splitting for easier execution"
                )

        # Check for multiple files (could indicate complexity)
        files_match = re.search(r'<files>(.*?)</files>', self.task_xml, re.DOTALL)
        if files_match:
            files_text = files_match.group(1)
            file_count = len([f for f in files_text.split(',') if f.strip()])

            if file_count > 5:
                self.warnings.append(
                    f"Task modifies {file_count} files - consider if it should be split"
                )

    def print_results(self):
        """Print validation results."""
        if not self.errors and not self.warnings:
            print(f"✓ {self.plan_file.name} is valid")
            return

        if self.errors:
            print(f"\n✗ {self.plan_file.name} has errors:\n")
            for error in self.errors:
                print(f"  ERROR: {error}")

        if self.warnings:
            print(f"\n⚠ {self.plan_file.name} has warnings:\n")
            for warning in self.warnings:
                print(f"  WARN: {warning}")


def validate_phase_dependencies(phase_dir: Path) -> List[str]:
    """Check for circular dependencies between tasks."""
    errors = []
    dependencies: Dict[str, List[str]] = {}

    # Extract dependencies from all plans
    for plan_file in sorted(phase_dir.glob("PLAN-*.md")):
        task_num = plan_file.stem.split('-')[1]
        content = plan_file.read_text(encoding='utf-8')

        # Look for depends attribute
        depends_match = re.search(r'depends="([^"]+)"', content)
        if depends_match:
            depends_on = depends_match.group(1).replace('task-', '')
            dependencies[task_num] = [depends_on]
        else:
            dependencies[task_num] = []

    # Check for circular dependencies (simple check)
    for task, deps in dependencies.items():
        for dep in deps:
            if dep in dependencies and task in dependencies[dep]:
                errors.append(
                    f"Circular dependency: Task {task} depends on {dep}, "
                    f"but Task {dep} depends on {task}"
                )

    return errors


def main():
    """Main validation function."""
    if len(sys.argv) < 2:
        print("Usage: python validate_plan.py <plan-file-or-phase-dir>")
        print("\nExamples:")
        print("  python validate_plan.py .gsd/phases/phase-1/PLAN-1.md")
        print("  python validate_plan.py .gsd/phases/phase-1/")
        sys.exit(1)

    path = Path(sys.argv[1])

    if not path.exists():
        print(f"Error: {path} does not exist")
        sys.exit(1)

    plan_files = []

    if path.is_file():
        plan_files = [path]
        phase_dir = path.parent
    elif path.is_dir():
        plan_files = sorted(path.glob("PLAN-*.md"))
        phase_dir = path

        if not plan_files:
            print(f"No PLAN-*.md files found in {path}")
            sys.exit(1)

    # Validate each plan file
    all_valid = True

    for plan_file in plan_files:
        validator = PlanValidator(plan_file)
        is_valid = validator.validate()
        validator.print_results()

        if not is_valid:
            all_valid = False

    # Check cross-file dependencies
    if len(plan_files) > 1:
        dep_errors = validate_phase_dependencies(phase_dir)
        if dep_errors:
            print("\n✗ Dependency errors:")
            for error in dep_errors:
                print(f"  ERROR: {error}")
            all_valid = False

    # Summary
    print("\n" + "="*60)
    if all_valid:
        print("✓ All plans valid!")
        sys.exit(0)
    else:
        print("✗ Validation failed - fix errors above")
        sys.exit(1)


if __name__ == "__main__":
    main()
