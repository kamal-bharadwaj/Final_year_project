"""
Quick fix for OpenMP library conflict
Run this before testing optimizations
"""
import os

# Fix OpenMP library conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

print("✅ Environment configured for testing")
print("   KMP_DUPLICATE_LIB_OK = TRUE (fixes OpenMP conflict)")

# Now run the actual test
exec(open('tests/test_optimizations.py').read())
