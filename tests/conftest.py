import sys
from unittest.mock import MagicMock

# Mock rvc_python module for testing when it's not installed
sys.modules['rvc_python'] = MagicMock()
sys.modules['rvc_python.infer'] = MagicMock()
