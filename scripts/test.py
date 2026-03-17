#!/usr/bin/env python3
"""
Test script for Agricultural Monitoring System

This script runs unit tests for all components of the system.
"""

import pytest
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def main():
    """Run all tests."""
    # Change to project root directory
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)
    
    # Run pytest
    pytest.main([
        "tests/",
        "-v",
        "--tb=short",
        "--cov=src",
        "--cov-report=html",
        "--cov-report=term-missing"
    ])

if __name__ == "__main__":
    main()
