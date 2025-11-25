"""ROCm compatibility testing script."""

import sys
import json
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from trainer.rocm.detector import get_rocm_detector

def main():
    """Run ROCm compatibility tests."""
    print("\nROCm Detection Results:")
    print("=" * 60)
    
    detector = get_rocm_detector()
    results = detector.detect_and_test()
    
    print(f"ROCm Available: {results['rocm_available']}")
    print(f"ROCm Version: {results.get('rocm_version', 'N/A')}")
    print(f"Device Name: {results.get('device_name', 'N/A')}")
    print(f"PyTorch Version: {results.get('pytorch_version', 'N/A')}")
    print(f"Is Nightly: {results['is_nightly']}")
    print(f"Is Known Buggy: {results['is_known_buggy']}")
    print(f"Tensor Tests Passed: {results['tensor_tests_passed']}")
    print(f"Recommendation: {results['recommendation']}")
    
    if results.get('tensor_test_diagnostics'):
        diag = results['tensor_test_diagnostics']
        if diag.get('errors'):
            print('\nErrors:')
            for error in diag['errors']:
                print(f"  - {error}")
    
    print('\n' + '=' * 60)
    print("\nFull Results (JSON):")
    print(json.dumps(results, indent=2))
    
    # Return exit code based on results
    if not results['rocm_available']:
        print("\nWARNING: ROCm not available. Install PyTorch with ROCm support.")
        return 1
    elif not results['tensor_tests_passed']:
        print("\nWARNING: ROCm tensor tests failed. Check errors above.")
        return 1
    else:
        print("\nSUCCESS: ROCm compatibility tests passed!")
        return 0

if __name__ == "__main__":
    sys.exit(main())













