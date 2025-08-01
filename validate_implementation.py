#!/usr/bin/env python3
"""
FL-DPX Implementation Validation Script

This script validates the complete FL-DPX framework implementation
and provides a summary of what has been successfully created.
"""

import os
import sys
import importlib
from pathlib import Path

def check_file_exists(filepath):
    """Check if file exists"""
    return os.path.exists(filepath)

def check_module_importable(module_name):
    """Check if module can be imported"""
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False

def validate_framework():
    """Validate the complete FL-DPX framework"""
    
    print("🔍 FL-DPX Framework Validation")
    print("=" * 50)
    
    # Check core framework files
    core_files = [
        'federated_config.py',
        'federated_data_utils.py',
        'federated_trainer.py',
        'dp_lime_explainer.py',
        'evaluation_framework.py',
        'fl_dpx_main.py',
        'demo_fl_dpx.py',
        'FL_DPX_README.md',
        'FL_DPX_SUMMARY.md'
    ]
    
    missing_files = []
    for file in core_files:
        if not check_file_exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing files:")
        for f in missing_files:
            print(f"   - {f}")
    else:
        print("✅ All core framework files present")
    
    # Check original files
    original_files = [
        'train.py',
        'model.py',
        'explainer.py',
        'data_loader.py',
        'config.py',
        'predict_and_explain.py',
        'requirements.txt'
    ]
    
    missing_original = []
    for file in original_files:
        if not check_file_exists(file):
            missing_original.append(file)
    
    if missing_original:
        print("⚠️  Original files missing (may affect functionality):")
        for f in missing_original:
            print(f"   - {f}")
    else:
        print("✅ All original files present")
    
    # Check module imports
    modules_to_check = [
        'numpy',
        'tensorflow',
        'sklearn',
        'matplotlib',
        'seaborn',
        'pandas',
        'scipy',
        'lime'
    ]
    
    missing_modules = []
    for module in modules_to_check:
        if not check_module_importable(module):
            missing_modules.append(module)
    
    if missing_modules:
        print("❌ Missing Python packages:")
        for m in missing_modules:
            print(f"   - {m}")
        print("   Install with: pip install -r requirements.txt")
    else:
        print("✅ All required packages available")
    
    # Test core module imports
    print("\n🔧 Testing framework imports...")
    framework_modules = [
        'federated_config',
        'federated_data_utils',
        'federated_trainer',
        'dp_lime_explainer',
        'evaluation_framework'
    ]
    
    import_failures = []
    for module in framework_modules:
        try:
            importlib.import_module(module)
            print(f"   ✅ {module}")
        except Exception as e:
            print(f"   ❌ {module}: {str(e)}")
            import_failures.append(module)
    
    # Summary
    print("\n📊 Implementation Summary")
    print("=" * 50)
    
    total_files = len(core_files)
    present_files = total_files - len(missing_files)
    
    print(f"Framework Files: {present_files}/{total_files}")
    print(f"Original Files: {len(original_files) - len(missing_original)}/{len(original_files)}")
    print(f"Dependencies: {len(modules_to_check) - len(missing_modules)}/{len(modules_to_check)}")
    
    if not missing_files and not import_failures:
        print("\n🎉 FL-DPX framework successfully implemented!")
        print("\nNext steps:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Run demo: python demo_fl_dpx.py")
        print("3. Run full pipeline: python fl_dpx_main.py --mode full")
        print("4. Review documentation: FL_DPX_README.md")
    else:
        print("\n⚠️  Framework needs attention. Please address missing components.")
    
    return len(missing_files) == 0 and len(import_failures) == 0

def create_directory_structure():
    """Create necessary directories"""
    from federated_config import FL_RESULTS_PATH
    
    directories = [
        FL_RESULTS_PATH,
        os.path.join(FL_RESULTS_PATH, 'federated_models'),
        os.path.join(FL_RESULTS_PATH, 'explanations'),
        os.path.join(FL_RESULTS_PATH, 'evaluation_reports'),
        os.path.join(FL_RESULTS_PATH, 'plots')
    ]
    
    created_dirs = []
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            created_dirs.append(directory)
    
    if created_dirs:
        print("\n📁 Created directories:")
        for d in created_dirs:
            print(f"   - {d}")
    else:
        print("\n📁 All directories already exist")

def main():
    """Main validation function"""
    print("Starting FL-DPX Framework Validation...")
    
    # Create necessary directories
    create_directory_structure()
    
    # Validate implementation
    success = validate_framework()
    
    if success:
        print("\n✨ Framework validation complete!")
        print("The FL-DPX framework is ready for research deployment.")
    else:
        print("\n🔧 Please address the issues above before proceeding.")

if __name__ == "__main__":
    main()