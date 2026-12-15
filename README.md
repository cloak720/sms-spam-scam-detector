# AI Mini Project: SMS Spam and Scam Detector

MCA Semester I · Artificial Intelligence (25MCAC104) · Project 3 (NLP)

The project lives in [`sms_spam_detector/`](sms_spam_detector/): see its
[README](sms_spam_detector/README.md) for how it works, the data and the results.

## Quick start
```
cd sms_spam_detector
pip install -r requirements.txt
python train.py            # downloads the UCI dataset if missing, trains, writes outputs/
python -m streamlit run app.py
```

`.launch/launch.json` holds a run configuration for the web app
(`python -m streamlit run sms_spam_detector/app.py` on port 8501), run from this folder.
