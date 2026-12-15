"""Rule-based checks for suspicious links and words.

Each rule gives a 0/1 feature for the classifier and, when it fires,
a short reason that is shown to the user.
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SHORTENERS = r"(bit\.ly|tinyurl\.com|goo\.gl|cutt\.ly|rb\.gy|is\.gd|t\.co|ow\.ly|shorturl\.at|tiny\.cc)"
BAD_TLDS = r"\.(xyz|top|click|info|online|site|live|buzz|work|loan|win|link)\b"

# (feature name, regex, reason shown to the user)
RULES = [
    ("has_link", r"(https?://|www\.|\b[a-z0-9-]+\.(com|in|net|org|co|ly|xyz|top|click|info|online|site|live|me|io|gl|link)\b)",
     "Contains a web link"),
    ("short_link", SHORTENERS, "Uses a link shortener that hides the real address"),
    ("odd_domain", BAD_TLDS, "Link uses a domain ending often seen in scams"),
    ("ip_link", r"https?://\d{1,3}(\.\d{1,3}){3}", "Link points to a raw IP address"),
    ("urgency", r"\b(urgent(ly)?|immediately|asap|today only|within \d+ ?(hours|hrs|mins)|last (chance|date|warning)|"
                r"expire[sd]?|act now|hurry|final notice|tonight)\b",
     "Uses urgency or pressure words"),
    ("threat", r"\b(blocked|suspended|deactivated|disconnected|freeze|frozen|penalty|legal action|arrest|terminated)\b",
     "Threatens to block, cut off or punish"),
    ("kyc_bank", r"\b(kyc|pan ?card|aadhaar|aadhar|account (update|verify|verification)|net ?banking|update your)\b",
     "Mentions KYC / PAN / Aadhaar / account update"),
    ("prize", r"\b(won|winner|win|prize|lottery|lucky draw|jackpot|congratulations|congrats|reward|cashback|gift)\b",
     "Promises a prize, reward or gift"),
    ("asks_secret", r"(?<!not )(?<!never )(?<!n't )\b(send|share|tell|reply with|forward|enter)\b.{0,25}\b(otp|pin|cvv|password|card number)\b",
     "Asks you to share an OTP, PIN, CVV or password"),
    ("easy_money", r"\b(part[- ]?time|work from home|earn|daily income|per day|per task|investment|double your|guaranteed return|"
                   r"instant loan|pre-?approved|loan approved)\b",
     "Offers easy money, a job or a loan"),
    ("chat_app", r"\b(telegram|whatsapp|wa\.me)\b", "Moves you to Telegram / WhatsApp"),
    ("call_now", r"\b(call|contact|ring|txt|text|sms|reply)\b.{0,15}(\+?\d[\d\s-]{8,}\d|now)",
     "Asks you to call or text a number"),
    ("fee_first", r"\b(registration fee|processing fee|delivery fee|customs|pay (rs|₹|inr)|small fee|refundable)\b",
     "Asks for a small payment first"),
]
# Signs typical of genuine bank / delivery / service messages. These are not
# shown as warnings; they give the classifier evidence for "ham", so that real
# OTP and debit alerts are less often flagged as scams.
SAFE_RULES = [
    ("safe_dont_share", r"\b(do not|don't|never) share\b"),
    ("safe_masked_acct", r"\b(a/c|acct|account|card)\b.{0,12}\b(xx+\d{2,}|ending \d{3,})"),
    ("safe_txn_alert", r"\b(debited|credited|avl bal|available balance|transaction id|txn|receipt)\b"),
    ("safe_not_you", r"\bnot (you|done by you)\b"),
    ("safe_delivered", r"\b(delivered|shipped|out for delivery|confirmed|successful(ly)?)\b"),
    ("safe_official", r"\b(official (app|site|website)|branch|registered mobile)\b"),
]

COMPILED = [(name, re.compile(rx, re.IGNORECASE), reason) for name, rx, reason in RULES]
SAFE_COMPILED = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in SAFE_RULES]
FEATURE_NAMES = ([name for name, _, _ in RULES] + ["many_caps", "many_exclaim"]
                 + [name for name, _ in SAFE_RULES])


def rule_flags(text: str) -> dict:
    """Return {feature_name: 0 or 1} for one message."""
    text = str(text)
    flags = {name: int(bool(rx.search(text))) for name, rx, _ in COMPILED}
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / len(letters) if letters else 0
    flags["many_caps"] = int(len(letters) > 15 and caps > 0.35)
    flags["many_exclaim"] = int(text.count("!") >= 2)
    for name, rx in SAFE_COMPILED:
        flags[name] = int(bool(rx.search(text)))
    return flags


def rule_reasons(text: str) -> list:
    """Human-readable reasons for every rule that fires."""
    flags = rule_flags(text)
    reasons = [reason for name, _, reason in COMPILED if flags[name]]
    if flags["many_caps"]:
        reasons.append("Lots of CAPITAL letters")
    if flags["many_exclaim"]:
        reasons.append("Several exclamation marks")
    return reasons


class RuleFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: list of raw messages -> matrix of rule flags."""

    def __init__(self, weight=1.0):
        self.weight = weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [[rule_flags(t)[n] for n in FEATURE_NAMES] for t in X]
        return np.asarray(rows, dtype=float) * self.weight

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES, dtype=object)


if __name__ == "__main__":
    for msg in [
        "Dear customer your SBI KYC is expired, account will be blocked today. Update: http://sbi-kyc.xyz",
        "123456 is your OTP for login. Do not share it with anyone.",
        "Hey, are we meeting at 5 near the library?",
    ]:
        print(msg, "->", rule_reasons(msg))
