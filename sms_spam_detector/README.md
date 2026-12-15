# SMS Spam and Scam Detector (Project 3)

Classifies an SMS as **ham** (legitimate), **spam** (unwanted advert) or **scam**
(fraud: fake KYC, lottery, parcel, job offer, electricity bill, loan, ...).

## How it works
1. **Text cleaning** (`preprocess.py`): lower-case; links, phone numbers, money amounts
   and numbers become tokens (`urltoken`, `phonetoken`, `moneytoken`, `numtoken`).
2. **Features** (`model.py`):
   - word 1–2 grams (TF-IDF)
   - character 3–5 grams (TF-IDF), catches tricks like `acc0unt`, `fr33`
   - **rule features** (`rules.py`): regular expressions for links, link shorteners,
     odd domains, urgency words, threats, KYC/PAN/Aadhaar, prizes, OTP/PIN requests,
     easy-money/job offers, Telegram/WhatsApp, "pay a small fee", CAPS, `!!`
3. **Classifier**: Multinomial Naive Bayes; smoothing (alpha) and rule weight chosen by 5-fold cross-validation.
4. **Explanation**: for each prediction, the words and rules that raised the
   spam/scam score most (Naive Bayes log-probability difference × feature value).

## Data
- `data/SMSSpamCollection`: UCI SMS Spam Collection (5,574 messages, ham/spam).
  `python train.py --download` fetches it, or download it from
  https://archive.ics.uci.edu/dataset/228/sms+spam+collection.
- `data/own_messages.csv`: Indian scam messages (numbers removed, shown as `XXXXXXXXXX`),
  Indian legitimate messages (bank alerts, OTPs, college notices) and Indian promo spam.
  **This is a starter set; replace or extend it with messages your team collects**
  (the brief asks for 100+ real scam messages). Columns: `text,label,category`.

Half of the own messages are used for training (so the model learns the `scam` class),
the other half is held out for the separate evaluation.

## Run
```
pip install -r requirements.txt
python train.py --download     # first time; later just: python train.py
python predict.py "Your KYC expired, update at http://bit.ly/x"
streamlit run app.py
```

## Outputs (`outputs/`)
| File | Use in report |
|---|---|
| `metrics.txt` | accuracy, precision/recall/F1, rule ablation, per-category scam recall |
| `confusion_public.png`, `confusion_own.png` | confusion matrices |
| `roc_curve.png` | ROC curves for spam, scam and unwanted |
| `false_positives.csv` | legitimate messages wrongly flagged (false-alarm analysis) |
| `false_negatives.csv` | spam/scam that got through |
| `threshold_tradeoff.csv` | false alarms vs missed spam for different thresholds |

## Dataset credit
UCI SMS Spam Collection: T. A. Almeida and J. M. Gómez Hidalgo, UCI Machine Learning
Repository, 2011, https://doi.org/10.24432/C5CC84 (licensed CC BY 4.0). A copy is included
in `data/SMSSpamCollection`.
