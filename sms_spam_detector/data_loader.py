"""Load the UCI SMS Spam Collection and the team's own messages."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
UCI_FILE = DATA_DIR / "SMSSpamCollection"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
OWN_FILE = DATA_DIR / "own_messages.csv"


def download_uci():
    """Download the UCI SMS Spam Collection (about 200 KB) into data/."""
    print(f"Downloading UCI SMS Spam Collection from {UCI_URL} ...")
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        UCI_FILE.write_bytes(zf.read("SMSSpamCollection"))
    print(f"Saved to {UCI_FILE}")


def load_uci():
    """5,574 English SMS messages labelled ham / spam (tab separated)."""
    if not UCI_FILE.exists():
        raise FileNotFoundError(
            f"{UCI_FILE} not found. Run `python train.py --download` or download it from\n"
            "https://archive.ics.uci.edu/dataset/228/sms+spam+collection and put the "
            "file SMSSpamCollection in the data/ folder."
        )
    df = pd.read_csv(UCI_FILE, sep="\t", header=None, names=["label", "text"],
                     quoting=3, encoding="utf-8")
    df["category"] = "uci"
    df["source"] = "uci"
    return df.drop_duplicates("text").reset_index(drop=True)


def load_own():
    """Team-collected Indian messages: label is ham / spam / scam, plus a category."""
    df = pd.read_csv(OWN_FILE)
    df["source"] = "own"
    return df.drop_duplicates("text").reset_index(drop=True)
