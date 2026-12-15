"""Text cleaning for SMS messages.

Phone numbers, links, amounts and other numbers are replaced by placeholder
tokens, so the model learns "this message contains a link" instead of
memorising one particular link or number.
"""
import re

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|net|org|co|ly|xyz|top|"
    r"click|info|online|site|live|me|io|gl|link)(?:/\S*)?)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{8,}\d)")
MONEY_RE = re.compile(
    r"((?:rs\.?|inr|₹|£|\$|usd)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:rs|rupees|inr|lakh|lakhs|crore|k)\b)",
    re.IGNORECASE,
)
NUM_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case the message and replace links, numbers, etc. with tokens."""
    text = str(text)
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s!?]", " ", text)  # keep letters and ! ?
    return SPACE_RE.sub(" ", text).strip()


if __name__ == "__main__":
    sample = "URGENT! Your KYC expired. Update at http://bit.ly/abc or call +91 98765 43210. Win Rs.5,000 now!"
    print(sample)
    print(clean_text(sample))
