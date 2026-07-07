from unittest.mock import patch
import sys
sys.path.insert(0, '')
import tests.test_router
print("Imported test_router!")
import unittest
unittest.main(module='tests.test_router', exit=False)
