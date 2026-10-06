import sys
from pathlib import Path

# Add project root directory to sys.path for pytest resolution
root = Path(__file__).parent
sys.path.insert(0, str(root))