"""Classify SMS messages from the command line.

    python predict.py "Your KYC has expired, update now at http://bit.ly/x"
    python predict.py            # interactive mode, type messages one by one
"""
import sys

from model import load_model, predict_message

ICONS = {"ham": "LEGITIMATE", "spam": "SPAM (unwanted advert)", "scam": "SCAM (possible fraud!)"}


def show(pipe, text):
    r = predict_message(pipe, text)
    print(f"\nMessage : {text}")
    print(f"Result  : {ICONS[r['label']]}")
    print("Scores  : " + ", ".join(f"{k} {v:.0%}" for k, v in r["probabilities"].items()))
    if r["rule_warnings"]:
        print("Warnings:")
        for w in r["rule_warnings"]:
            print(f"  - {w}")
    if r["label"] != "ham" and r["top_features"]:
        print("Words that raised the score: " +
              ", ".join(f"'{f['feature']}'" for f in r["top_features"] if f["type"] != "chars"))


def main():
    pipe = load_model()
    if len(sys.argv) > 1:
        show(pipe, " ".join(sys.argv[1:]))
        return
    print("Type an SMS and press Enter (empty line to quit).")
    while True:
        text = input("\nSMS> ").strip()
        if not text:
            break
        show(pipe, text)


if __name__ == "__main__":
    main()
