"""Original engine tokenization."""
import re


def tokens(text):
    return re.findall('[^\\W_]+', text)

