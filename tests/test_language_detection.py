import sys
import os
import pytest

# Add the src directory to the path so we can import from it
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from core.language_detector import detect_language

def test_detect_language_english():
    text = "Hello, how are you?"
    assert detect_language(text) == "english"

def test_detect_language_arabic():
    text = "مرحباً، كيف حالك؟"
    assert detect_language(text) == "arabic"

def test_detect_language_iraqi():
    text = "هواي، شلونك؟"
    assert detect_language(text) == "iraqi"

def test_detect_language_mixed():
    text = "Hello, شلونك؟"
    assert detect_language(text) == "english"  # Assuming English is prioritized

def test_detect_language_empty():
    text = ""
    assert detect_language(text) == "english"  # Default to English for empty input

def test_detect_language_digits():
    text = "12345"
    assert detect_language(text) == "english"  # Default to English for numeric input

def test_detect_language_non_english_arabic():
    text = "هذا نص باللغة العربية"
    assert detect_language(text) == "arabic"