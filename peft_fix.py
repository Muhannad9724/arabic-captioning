"""Import this before peft.

This machine has a preinstalled NVIDIA package (transformer_engine) that fails to load
and crashes peft. We do not use it, so we tell Python to treat it as not installed.
"""
import sys

sys.modules["transformer_engine"] = None
