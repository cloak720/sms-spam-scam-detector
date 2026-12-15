"""SMS Shield: Streamlit web page for the SMS Spam and Scam Detector.

Retro desktop look: pixel boot screen, classic-Mac windows, CRT scanlines and
pixel-art animations (a scam envelope flying into the shield and getting blocked).

    streamlit run app.py
"""
import html
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from model import load_model, predict_message

OUT = Path(__file__).parent / "outputs"
st.set_page_config(page_title="SMS Shield", page_icon="🛡️", layout="wide")

INK, ACC, WIN = "#1f2470", "#4a50c8", "#eef0fb"
RED, AMBER, GREEN = "#d0243a", "#d98a00", "#1f9a5c"

# ---------------------------------------------------------------- pixel art
PAL = {"#": INK, ".": "#ffffff", "b": ACC, "r": RED, "c": "#d5d8f2", "g": GREEN, "y": "#f2b70f"}


def pix(rows, size=4, cls=""):
    """Turn ASCII art into a crisp pixel SVG (one character = one pixel)."""
    w = max(len(r) for r in rows)
    rects = "".join(f'<rect x="{x}" y="{y}" width="1.02" height="1.02" fill="{PAL[ch]}"/>'
                    for y, row in enumerate(rows) for x, ch in enumerate(row) if ch in PAL)
    return (f'<svg class="{cls}" width="{w * size}" height="{len(rows) * size}" viewBox="0 0 {w} {len(rows)}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">{rects}</svg>')


ENVELOPE = ["#############", "##.........##", "#.#.......#.#", "#..#.....#..#", "#...#...#...#",
            "#....#.#....#", "#.....#.....#", "#...........#", "#############"]
SCAM_ENV = ["rrrrrrrrrrrrr", "rr.........rr", "r.r.......r.r", "r..r.....r..r", "r...r...r...r",
            "r....r.r....r", "r.....r.....r", "r...........r", "rrrrrrrrrrrrr"]
SHIELD = ["###########", "#bbbbbbbbb#", "#bbbbbbb.b#", "#bbbbbb.bb#", "#b.bbb.bbb#", "#bb.b.bbbb#",
          "#bbb.bbbbb#", " #bbbbbbb# ", "  #bbbbb#  ", "   #bbb#   ", "    ###    "]
CLOUD = ["    cccc     ", "  cccccccc   ", " cccccccccccc", "ccccccccccccc"]
INBOX = ["#############", "#...........#", "#...........#", "####.....####", "#..#######..#",
         "#...........#", "#############"]
CHART = ["#############", "#...........#", "#.......##..#", "#....##.##..#", "#.##.##.##..#",
         "#.##.##.##..#", "#############"]
TRASH = ["   #####   ", "###########", " #.......# ", " #.#.#.#.# ", " #.#.#.#.# ", " #.#.#.#.# ",
         " #.......# ", " ######### "]
WARN = ["   r   ", "  rrr  ", "  r.r  ", " rr.rr ", " rrrrr ", "rrr.rrr", "rrrrrrr"]
OK = ["      g", "     gg", "g   gg ", "gg gg  ", " ggg   ", "  g    "]

# ---------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400;500;600;700&family=Silkscreen&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root { --ink:INK; --acc:ACC; --win:WIN; --red:RED; --amber:AMBER; --green:GREEN; }
.stApp { background-color:#8b90e2;
  background-image: radial-gradient(rgba(31,36,112,.22) 1px, transparent 1.2px);
  background-size: 4px 4px; }
.stApp, .stMarkdown p, .stMarkdown li, label p, textarea, input, .stTabs button p, div.stButton button p,
.stDownloadButton button p, .stFileUploader section { font-family:'IBM Plex Mono', monospace !important; color:var(--ink); }
[data-testid="stMarkdownContainer"] { font-family:'IBM Plex Mono', monospace !important; color:var(--ink); }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none !important; }
.block-container { max-width: 1000px; padding-top: 3.4rem !important; padding-bottom: 4rem; }

/* CRT scanlines + vignette over everything */
.crt { position:fixed; inset:0; pointer-events:none; z-index:9998;
  background: repeating-linear-gradient(0deg, rgba(20,24,80,.07) 0 1px, transparent 1px 3px); }
.crt::after { content:""; position:absolute; inset:0; box-shadow: inset 0 0 160px rgba(20,24,80,.35); }

/* boot screen */
.boot { position:fixed; inset:0; z-index:9999; background:#e8e9f6; display:flex; flex-direction:column;
  align-items:center; justify-content:center; gap:14px; animation: bootOut .35s steps(3) 2.1s forwards; }
.boot .logo { font-family:'Pixelify Sans'; font-size:64px; font-weight:600; color:var(--acc); letter-spacing:-1px; }
.boot .bar { width:220px; height:8px; border:2px solid var(--ink); background:#fff; }
.boot .bar div { height:100%; background:var(--acc); width:0; animation: load 1.8s steps(14) .2s forwards; }
.boot small { font-family:'Silkscreen'; font-size:11px; color:var(--ink); }
.boot small::after { content:"Loading spam filters"; animation: bootTxt 1.9s steps(1) forwards; }
@keyframes load { to { width:100%; } }
@keyframes bootTxt { 40% { content:"Training Naive Bayes..."; } 75% { content:"Arming red-flag rules..."; } 100% { content:"Ready."; } }
@keyframes bootOut { to { opacity:0; visibility:hidden; } }

/* menu bar */
.menubar { position:fixed; top:0; left:0; right:0; height:30px; z-index:1000; display:flex; align-items:center;
  gap:18px; padding:0 14px; background:#f4f5fc; border-bottom:2px solid var(--ink);
  font-family:'Pixelify Sans'; font-size:15px; font-weight:600; color:var(--ink); }
.menubar .sp { flex:1; }
.menubar .key { border:2px solid var(--ink); border-radius:7px; padding:0 8px; background:#fff;
  box-shadow: 1px 1px 0 var(--ink); font-size:13px; }
.menubar .key i { font-style:normal; background:var(--ink); color:#fff; border-radius:3px; padding:0 4px; margin-left:6px; font-size:11px; }
.menubar .status { font-family:'Silkscreen'; font-size:10px; display:flex; align-items:center; gap:6px; }
.menubar .led { width:8px; height:8px; background:var(--green); animation: blink 1.2s steps(1) infinite; }
@keyframes blink { 50% { opacity:.2; } }

/* desktop icons */
.desk { position:fixed; left:22px; top:70px; display:flex; flex-direction:column; gap:22px; z-index:5; }
.desk div { display:flex; flex-direction:column; align-items:center; gap:4px; }
.desk span { font-family:'Pixelify Sans'; font-size:13px; font-weight:600; color:var(--ink);
  background:#fff; border:1px solid var(--ink); padding:0 5px; }
.desk .trash svg { animation: wiggle 6s steps(1) infinite; transform-origin: 50% 100%; }
@keyframes wiggle { 0%,88% { transform:none; } 90% { transform: rotate(-6deg); } 93% { transform: rotate(6deg); } 96% { transform:none; } }
@media (max-width: 1250px) { .desk { display:none; } }

/* windows = keyed Streamlit containers */
[class*="st-key-win"] { background:var(--win); border:2px solid var(--ink); box-shadow: 3px 3px 0 var(--ink);
  padding: 0 18px 18px !important; gap: .75rem; position:relative; animation: winIn .45s steps(5) both; }
[class*="st-key-win"]::after { content:""; position:absolute; right:3px; bottom:3px; width:9px; height:9px;
  border:2px solid var(--ink); background:#fff; }
@keyframes winIn { from { opacity:0; transform: scale(.94) translateY(10px); } to { opacity:1; transform:none; } }
.st-key-win_hero { animation-delay: 2.2s; } .st-key-win_compose { animation-delay: 2.35s; }
.st-key-win_report { animation-delay: 2.5s; }

.tbar { margin: 0 -18px; height:24px; display:flex; align-items:center; justify-content:center; position:relative;
  border-bottom:2px solid var(--ink); padding: 5px 6px; background-clip: content-box;
  background-image: repeating-linear-gradient(180deg, var(--ink) 0 1px, #fff 1px 3px); }
.tbar .ttl { background:var(--win); padding: 0 12px; font-family:'Pixelify Sans'; font-weight:600; font-size:15px; color:var(--ink); }
.tbar.plain { background:#dfe1f3; background-image:none; background-clip:border-box; }
.tbar.plain .ttl { background:transparent; color:#5d62a8; }
.tbar .box { position:absolute; left:10px; width:13px; height:13px; border:2px solid var(--ink); background:var(--win); }

/* hero banner with animation */
.banner { position:relative; height:84px; margin: 0 -18px; border-bottom:2px solid var(--ink); overflow:hidden;
  background: linear-gradient(#f7f8fe, #e9ebfa); }
.banner::after { content:""; position:absolute; left:0; right:0; bottom:0; height:8px;
  background: repeating-conic-gradient(var(--ink) 0 25%, transparent 0 50%) 0 0/4px 4px; opacity:.55; }
.banner .wordmark { position:absolute; left:20px; top:18px; font-family:'Pixelify Sans'; font-weight:600;
  font-size:40px; color:var(--acc); letter-spacing:-1px; }
.banner .cloud { position:absolute; animation: drift linear infinite; }
.banner .c1 { top:12px; animation-duration: 38s; } .banner .c2 { top:40px; animation-duration: 55s; animation-delay:-20s; }
.banner .c3 { top:22px; animation-duration: 46s; animation-delay:-33s; }
@keyframes drift { from { left:105%; } to { left:-15%; } }
.banner .fly { position:absolute; top:30px; left:30%; animation: fly 5s steps(30) infinite; }
@keyframes fly {
  0% { left:28%; opacity:0; transform: translateY(0); } 6% { opacity:1; }
  30% { transform: translateY(-6px); } 55% { transform: translateY(4px); }
  72% { left:79%; transform: translateY(0); opacity:1; }
  74% { left:77%; } 76% { left:79%; } 78% { left:77.5%; opacity:1; }
  84%,100% { left:78%; opacity:0; } }
.banner .shield { position:absolute; right:26px; top:14px; animation: bob 1.6s steps(2) infinite; }
@keyframes bob { 50% { transform: translateY(-3px); } }
.banner .blocked { position:absolute; right:78px; top:8px; font-family:'Silkscreen'; font-size:11px;
  color:#fff; background:var(--red); padding:1px 6px; border:2px solid var(--ink); opacity:0;
  animation: pop 5s steps(1) infinite; }
@keyframes pop { 0%,72% { opacity:0; } 73%,92% { opacity:1; } 93%,100% { opacity:0; } }
.hero-body { padding-top: 6px; }
.badge { display:inline-block; font-family:'Silkscreen'; font-size:11px; color:#fff; background:var(--acc);
  padding: 2px 8px; }
.hero-body h1 { font-family:'Pixelify Sans' !important; font-weight:700 !important; font-size:2.7rem !important;
  color:var(--ink) !important; margin: 10px 0 2px !important; padding:0 !important; letter-spacing:-1px; }
.hero-body h3 { font-family:'Pixelify Sans' !important; font-weight:600 !important; font-size:1.3rem !important;
  color:var(--ink) !important; margin:0 0 6px !important; padding:0 !important; }
.hero-body p { margin:0; font-size:.95rem; }
.typed { display:inline-block; overflow:hidden; white-space:nowrap; border-right:2px solid var(--ink);
  width:0; animation: type 2.4s steps(61) 2.7s forwards, caret .8s steps(1) infinite; }
@keyframes type { to { width: 37em; } }
@keyframes caret { 50% { border-color: transparent; } }

/* tabs */
.stTabs [role="tablist"] { gap:10px; border-bottom:none !important; box-shadow:none !important; padding: 4px 0 8px; }
.stTabs [role="tab"] { background:#fff; border:2px solid var(--ink) !important; border-radius:8px; padding: 4px 14px !important;
  box-shadow: 2px 2px 0 var(--ink); height:auto; cursor:pointer; }
.stTabs [role="tab"] p { font-family:'Pixelify Sans' !important; font-weight:600; font-size:15px; color:var(--ink); }
.stTabs [role="tab"]:hover { background:#e3e5fa; }
.stTabs [role="tab"][aria-selected="true"] { background:var(--ink); }
.stTabs [role="tab"][aria-selected="true"] p { color:#fff !important; }
.stTabs [role="tablist"] > :not([role="tab"]) { display:none; }

/* buttons & inputs */
div.stButton > button, .stDownloadButton > button { background:#fff; border:2px solid var(--ink); border-radius:8px;
  box-shadow: 2px 2px 0 var(--ink); color:var(--ink); transition:none; }
div.stButton > button:hover, .stDownloadButton > button:hover { background:#e3e5fa; color:var(--ink); border-color:var(--ink); }
div.stButton > button:active { transform: translate(2px,2px); box-shadow:none; }
div.stButton > button { padding: 2px 6px; min-height: 34px; }
div.stButton > button p { font-family:'Pixelify Sans' !important; font-weight:600; font-size:14px; white-space:nowrap; overflow:visible; }
div.stButton > button[kind="primary"] { background:var(--ink); color:#fff; }
div.stButton > button[kind="primary"] p { color:#fff !important; font-size:16px; }
div.stButton > button[kind="primary"]:hover { background:var(--acc); }
.stTextArea textarea { background:#fff !important; border-radius:0 !important; font-size:.95rem !important; }
.stTextArea [data-baseweb="textarea"] { border:2px solid var(--ink) !important; border-radius:0 !important; }

/* result pieces */
.scan-wrap { font-family:'Silkscreen'; font-size:11px; animation: scanHide2 .01s 1s forwards; height:30px; overflow:hidden; }
.scan-wrap .bar { height:10px; border:2px solid var(--ink); background:#fff; margin-top:4px; }
.scan-wrap .bar div { height:100%; width:0; background: repeating-linear-gradient(90deg, var(--acc) 0 6px, transparent 6px 8px);
  animation: load .9s steps(10) forwards; }
@keyframes scanHide2 { to { height:0; margin:0; } }
.late { opacity:0; animation: appear .3s steps(3) 1s forwards; }
.late2 { opacity:0; animation: appear .3s steps(3) 1.25s forwards; }
@keyframes appear { to { opacity:1; } }
.vbadge { display:inline-block; font-family:'Silkscreen'; font-size:11px; color:#fff; padding:2px 8px; }
.vtitle { font-family:'Pixelify Sans'; font-weight:700; font-size:2.2rem; line-height:1.1; margin:8px 0 2px; }
.vsub { font-size:.9rem; margin-bottom:12px; }
.scam-blink { animation: appear .3s steps(3) 1s forwards, flash .5s steps(1) 1.3s 4; }
@keyframes flash { 50% { color: var(--ink); } }
.thead { display:flex; justify-content:space-between; font-family:'Pixelify Sans'; font-weight:600; font-size:13px;
  border-top:2px solid var(--ink); border-bottom:1px solid var(--ink); padding:3px 0; margin: 0 -18px; padding: 3px 18px; }
.prow { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #b9bce3;
  margin: 0 -18px; padding: 8px 18px; }
.prow.on { background:#e2e4f8; }
.prow .nm { font-family:'Pixelify Sans'; font-weight:700; font-size:1.25rem; }
.prow .ds { font-size:.75rem; color:#4b4f8f; }
.prow .pc { font-family:'Pixelify Sans'; font-weight:700; font-size:2rem; color:var(--acc); }
.risk-lbl { display:flex; justify-content:space-between; font-family:'Pixelify Sans'; font-weight:600; margin: 12px 0 4px; }
.blocks { display:flex; gap:3px; }
.blocks i { flex:1; height:16px; border:2px solid var(--ink); background:#fff; }
.blocks i.f { animation: fillB .01s steps(1) both; }
@keyframes fillB { from { background-color:#fff; } }
.flag { display:flex; align-items:center; gap:10px; padding:7px 0; border-bottom:1px dashed #b9bce3; font-size:.9rem; }
.msg { font-size:.98rem; line-height:1.75; background:#fff; border:2px solid var(--ink); padding:12px 14px; word-break:break-word; }
.msg mark { background:#ffd84d; color:var(--ink); padding:0 3px; border-bottom:2px solid var(--ink); }
.empty { text-align:center; padding: 34px 10px; }
.empty .cur { display:inline-block; width:10px; height:18px; background:var(--ink); vertical-align:middle;
  animation: blink 1s steps(1) infinite; }
.empty svg { animation: bob 1.6s steps(2) infinite; }
.hist { display:flex; gap:10px; align-items:center; font-size:.8rem; padding:6px 0; border-bottom:1px dashed #b9bce3; }
.hist b { font-family:'Silkscreen'; font-size:10px; color:#fff; padding:1px 6px; white-space:nowrap; }
.stat { text-align:center; padding: 6px 0 2px; }
.stat .num { font-family:'Pixelify Sans'; font-weight:700; font-size:2.4rem; color:var(--acc); line-height:1.1; }
.stat .lbl { font-family:'Silkscreen'; font-size:10px; }
.tip { display:flex; gap:12px; margin: 10px 0; font-size:.88rem; align-items:flex-start; }
.tip .n { font-family:'Pixelify Sans'; font-weight:700; background:var(--ink); color:#fff; padding:0 7px; }
.foot { text-align:center; font-family:'Silkscreen'; font-size:10px; color:var(--ink); margin-top:18px; }
[data-testid="stExpander"] details { border:2px solid var(--ink) !important; border-radius:0 !important; background:#fff; }
</style>
"""
for k, v in {"INK": INK, "ACC": ACC, "WIN": WIN, "RED": RED, "AMBER": AMBER, "GREEN": GREEN}.items():
    CSS = CSS.replace(f":{k};", f":{v};")


def md(s):
    """Render HTML through st.markdown (strip indentation so it is not read as a code block)."""
    st.markdown("\n".join(line.strip() for line in s.strip().splitlines() if line.strip()), unsafe_allow_html=True)


def title_bar(title, stripes=True):
    cls = "tbar stripes" if stripes else "tbar plain"
    md(f'<div class="{cls}"><span class="box"></span><span class="ttl">{title}</span></div>')


VERDICT = {
    "scam": (RED, "HIGH RISK", "Scam detected.", "Don't tap links, call numbers or share your OTP / PIN."),
    "spam": (AMBER, "LOW RISK", "Spam.", "Unwanted promotion. Probably harmless, but you didn't ask for it."),
    "ham": (GREEN, "ALL CLEAR", "Looks legitimate.", "No strong signs of spam or scam were found."),
}
NAMES = {"ham": "Legitimate", "spam": "Spam", "scam": "Scam"}
DESC = {"ham": "genuine message", "spam": "unwanted advertising", "scam": "fraud attempt"}
COLORS = {"ham": GREEN, "spam": AMBER, "scam": RED}

EXAMPLES = {
    "Fake KYC": "Dear customer your SBI KYC has expired. Account will be blocked today. Update now: http://bit.ly/sbi-kyc",
    "Job offer": "Part time job! Earn Rs 5000 per day from home. Contact HR on WhatsApp now",
    "Parcel": "India Post: your parcel is on hold. Pay Rs 25 redelivery fee urgently at http://indiapost-help.xyz",
    "Lottery": "Congratulations! Your number won Rs 25 lakh in KBC lucky draw. Call our manager on WhatsApp to claim",
    "Promo": "Mega sale! Flat 50% off on all shoes this weekend only. Visit our store",
    "Real OTP": "482913 is your OTP for SBI login. Do not share it with anyone.",
    "Friend": "Hey, are we still meeting at the library at 4?",
}


@st.cache_resource
def get_model():
    return load_model()


def highlight(text, words):
    safe = html.escape(text)
    for w in sorted(words, key=len, reverse=True):
        if "token" in w:
            continue
        pattern = r"\b" + r"\s+".join(map(re.escape, w.split())) + r"\b"
        safe = re.sub(pattern, lambda m: f"<mark>{m.group(0)}</mark>", safe, flags=re.IGNORECASE)
    return safe


def read_metrics():
    path = OUT / "metrics.txt"
    if not path.exists():
        return None
    txt = path.read_text(encoding="utf-8")
    acc = re.findall(r"2-class accuracy \(ham vs unwanted\): ([\d.]+)", txt)
    own3 = re.findall(r"3-class accuracy \(ham/spam/scam\): ([\d.]+)", txt)
    scam = re.search(r"Own collected messages.*?\n\s+scam\s+[\d.]+\s+([\d.]+)", txt, re.S)
    fp = re.search(r"False positives \(legit flagged\): (\d+) of (\d+)", txt)
    return {"uci": float(acc[0]) if acc else None, "own": float(own3[1]) if len(own3) > 1 else None,
            "scam_recall": float(scam.group(1)) if scam else None,
            "fp": (int(fp.group(1)), int(fp.group(2))) if fp else None, "raw": txt}


def stat(num, lbl):
    return f'<div class="stat"><div class="num">{num}</div><div class="lbl">{lbl}</div></div>'


# ---------------------------------------------------------------- page chrome
st.markdown(CSS, unsafe_allow_html=True)
md(f"""
<div class="boot"><div class="logo">SMS Shield</div><div class="bar"><div></div></div><small></small></div>
<div class="crt"></div>
<div class="menubar">{pix(SHIELD, 2)}<span>File</span><span>Scan</span><span>Help</span><span class="sp"></span>
<span class="status"><span class="led"></span>FILTER ONLINE</span>
<span class="key">Scan<i>⏎</i></span><span class="key">AI · 25MCAC104</span></div>
<div class="desk">
<div>{pix(ENVELOPE, 3)}<span>Messages</span></div>
<div>{pix(INBOX, 3)}<span>Inbox</span></div>
<div>{pix(CHART, 3)}<span>Reports</span></div>
<div class="trash">{pix(TRASH, 3)}<span>Spam</span></div>
</div>
""")

try:
    pipe = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.session_state.setdefault("history", [])
st.session_state.setdefault("sms", "")

# ---------------------------------------------------------------- hero window
with st.container(key="win_hero"):
    title_bar("SMS Shield")
    md(f"""
<div class="banner">
<div class="wordmark">SMS Shield</div>
<div class="cloud c1">{pix(CLOUD, 3)}</div><div class="cloud c2">{pix(CLOUD, 2)}</div><div class="cloud c3">{pix(CLOUD, 3)}</div>
<div class="fly">{pix(SCAM_ENV, 3)}</div>
<div class="blocked">BLOCKED!</div>
<div class="shield">{pix(SHIELD, 5)}</div>
</div>
<div class="hero-body">
<span class="badge">Module IV · NLP mini project</span>
<h1>Spam &amp; Scam Detector</h1>
<h3>Paste the message. Spot the scam.</h3>
<p><span class="typed">Fake KYC, lottery, parcel and job scams, caught in one click.</span></p>
</div>
""")

tab_check, tab_batch, tab_perf, tab_about = st.tabs(["Scan a message", "Batch scan", "Model report", "How it works"])

# ---------------------------------------------------------------- tab 1
with tab_check:
    left, right = st.columns([1, 1.05], gap="medium")
    with left:
        with st.container(key="win_compose"):
            title_bar("New Message")
            st.markdown("**Try an example**")
            cols = st.columns(3)
            for i, (name, msg) in enumerate(EXAMPLES.items()):
                if cols[i % 3].button(name, width="stretch", key=f"ex{i}"):
                    st.session_state.sms = msg
            st.text_area("Message text", key="sms", height=130,
                         placeholder="Paste an SMS here, e.g. Your account will be blocked today...")
            go = st.button("Scan message  ⏎", type="primary", width="stretch")

        text = st.session_state.sms.strip()
        if go and text:
            r = predict_message(pipe, text)
            st.session_state.history.insert(0, {"label": r["label"], "text": text})
            st.session_state.last = (text, r)

        if st.session_state.history:
            with st.container(key="win_recent"):
                title_bar("Recent scans", stripes=False)
                md("".join(f'<div class="hist"><b style="background:{COLORS[h["label"]]}">{NAMES[h["label"]].upper()}</b>'
                           f'<span>{html.escape(h["text"][:60])}{"…" if len(h["text"]) > 60 else ""}</span></div>'
                           for h in st.session_state.history[:5]))

    with right:
        with st.container(key="win_report"):
            title_bar("Scan Report")
            if go and not text:
                st.warning("Type or paste a message first.")
            if "last" in st.session_state:
                text, r = st.session_state.last
                label = r["label"]
                color, badge, title, sub = VERDICT[label]
                probs = r["probabilities"]
                risk = 1 - probs.get("ham", 0)
                n = round(risk * 20)
                blocks = "".join(
                    f'<i class="f" style="background-color:{GREEN if i < 7 else AMBER if i < 14 else RED};'
                    f'animation-delay:{1.05 + i * 0.04:.2f}s"></i>' if i < n else "<i></i>" for i in range(20))
                rows = "".join(
                    f'<div class="prow {"on" if c == label else ""}"><div><div class="nm">{NAMES[c]}</div>'
                    f'<div class="ds">{DESC[c]}</div></div><div class="pc">{probs.get(c, 0):.0%}</div></div>'
                    for c in ["scam", "spam", "ham"])
                # a unique id makes the scan animation replay for every new scan
                sid = len(st.session_state.history)
                md(f"""
<div class="scan-wrap" id="s{sid}">SCANNING MESSAGE...<div class="bar"><div></div></div></div>
<div class="late"><span class="vbadge" style="background:{color}">SCAN COMPLETE · {badge}</span>
<div class="vtitle {"scam-blink" if label == "scam" else ""}" style="color:{color}">{title}</div>
<div class="vsub">{sub}</div>
<div class="thead"><span>Class</span><span>Probability</span></div>{rows}
<div class="risk-lbl"><span>Risk level</span><span>{risk:.0%}</span></div>
<div class="blocks">{blocks}</div></div>
""")
                flags = ("".join(f'<div class="flag">{pix(WARN, 3)}<span>{html.escape(w)}</span></div>'
                                 for w in r["rule_warnings"]) if r["rule_warnings"] else
                         f'<div class="flag">{pix(OK, 3)}<span>No suspicious links or pressure words found.</span></div>')
                words = [f["feature"] for f in r["top_features"] if f["type"] == "words"] if label != "ham" else []
                md(f"""
<div class="late2"><div class="thead"><span>Red flags</span><span>{len(r["rule_warnings"])}</span></div>{flags}
<div class="risk-lbl"><span>{"Words that raised the score" if words else "Message"}</span></div>
<div class="msg">{highlight(text, words)}</div></div>
""")
                if label != "ham" and r["top_features"]:
                    with st.expander("All contributing features"):
                        st.dataframe(pd.DataFrame(r["top_features"]).round(3), hide_index=True, width="stretch")
            else:
                md(f"""<div class="empty">{pix(ENVELOPE, 6)}
<p style="margin-top:14px;font-family:'Pixelify Sans';font-size:1.2rem;font-weight:600">Waiting for a message <span class="cur"></span></p>
<p style="font-size:.85rem">Pick an example or paste an SMS, then press <b>Scan message</b>.</p></div>""")

# ---------------------------------------------------------------- tab 2
with tab_batch:
    with st.container(key="win_batch"):
        title_bar("Batch Scan")
        st.markdown("Paste several messages, **one per line**, or upload a CSV with a `text` column.")
        c1, c2 = st.columns([2, 1])
        many = c1.text_area("Messages", height=190, label_visibility="collapsed",
                            value="\n".join(list(EXAMPLES.values())[:6]))
        upload = c2.file_uploader("CSV file", type="csv")
        run = st.button("Scan all  ⏎", type="primary")
    if run:
        msgs = (pd.read_csv(upload)["text"].dropna().astype(str).tolist() if upload
                else [m.strip() for m in many.splitlines() if m.strip()])
        rows = []
        for m in msgs:
            r = predict_message(pipe, m)
            rows.append({"Result": NAMES[r["label"]], "Risk": round(1 - r["probabilities"]["ham"], 3),
                         "Message": m, "Red flags": len(r["rule_warnings"])})
        df = pd.DataFrame(rows)
        with st.container(key="win_batchres"):
            title_bar("Results", stripes=False)
            k = st.columns(4)
            for col, (lbl, val) in zip(k, [("Messages", len(df)), ("Legitimate", (df.Result == "Legitimate").sum()),
                                           ("Spam", (df.Result == "Spam").sum()), ("Scam", (df.Result == "Scam").sum())]):
                with col:
                    md(stat(val, lbl))
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f")})
            st.download_button("Download results (CSV)", df.to_csv(index=False), "sms_results.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab_perf:
    m = read_metrics()
    if m is None:
        st.info("Run `python train.py` to produce the evaluation results.")
    else:
        with st.container(key="win_stats"):
            title_bar("Model Report")
            cols = st.columns(4)
            for col, (num, lbl) in zip(cols, [
                    (f"{m['uci']:.1%}" if m["uci"] else "–", "UCI test accuracy"),
                    (f"{m['own']:.1%}" if m["own"] else "–", "Own messages accuracy"),
                    (f"{m['scam_recall']:.0%}" if m["scam_recall"] else "–", "Scams caught"),
                    (f"{m['fp'][0]}/{m['fp'][1]}" if m["fp"] else "–", "False alarms")]):
                with col:
                    md(stat(num, lbl))
        with st.container(key="win_charts"):
            title_bar("Charts", stripes=False)
            i1, i2, i3 = st.columns(3)
            for col, (img, cap) in zip((i1, i2, i3), [("confusion_public.png", "Confusion matrix · UCI test set"),
                                                      ("confusion_own.png", "Confusion matrix · own messages"),
                                                      ("roc_curve.png", "ROC curve")]):
                if (OUT / img).exists():
                    col.image(str(OUT / img), caption=cap, width="stretch")
            if (OUT / "threshold_tradeoff.csv").exists():
                st.markdown("**False alarms vs missed spam**  \nA message is flagged when its spam+scam probability "
                            "is above the threshold. Higher threshold → fewer false alarms, more spam slips through.")
                tt = pd.read_csv(OUT / "threshold_tradeoff.csv")
                st.line_chart(tt.set_index("threshold")[["false_alarms (ham flagged)", "missed (spam/scam passed)"]],
                              color=[AMBER, RED])
        if (OUT / "false_positives.csv").exists():
            with st.expander("Legitimate messages that were wrongly flagged"):
                st.dataframe(pd.read_csv(OUT / "false_positives.csv"), hide_index=True, width="stretch")
        with st.expander("Full metrics report"):
            st.code(m["raw"], language=None)

# ---------------------------------------------------------------- tab 4
with tab_about:
    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(key="win_how"):
            title_bar("How it works")
            md("""
<div class="tip"><span class="n">1</span><div><b>Clean the text.</b> Links, phone numbers and amounts become tokens such as <code>urltoken</code> and <code>moneytoken</code>.</div></div>
<div class="tip"><span class="n">2</span><div><b>Extract features.</b> Word pairs ("account blocked"), character pieces (to catch "acc0unt") and 15 red-flag rules.</div></div>
<div class="tip"><span class="n">3</span><div><b>Classify.</b> Naive Bayes trained on 4,200 messages (UCI SMS Spam Collection + Indian scam messages).</div></div>
<div class="tip"><span class="n">4</span><div><b>Explain.</b> The words and rules that pushed the score up are highlighted.</div></div>
""")
    with b:
        with st.container(key="win_tips"):
            title_bar("Stay safe")
            md(f"""
<div class="tip">{pix(WARN, 3)}<div><b>Never share OTP, PIN or CVV.</b> No bank or company will ever ask for them.</div></div>
<div class="tip">{pix(WARN, 3)}<div><b>Don't tap short links</b> (bit.ly, tinyurl) or odd domains (.xyz, .top).</div></div>
<div class="tip">{pix(WARN, 3)}<div><b>Urgency is a trick.</b> "Blocked today", "disconnected tonight": slow down and verify.</div></div>
<div class="tip">{pix(WARN, 3)}<div><b>Real prizes and jobs don't ask for fees.</b></div></div>
<div class="tip">{pix(OK, 3)}<div><b>Report fraud</b> on the cybercrime helpline <b>1930</b> or cybercrime.gov.in, and scam SMS on Sanchar Saathi (Chakshu).</div></div>
""")

md('<div class="foot">SMS Shield · AI mini project · results are a warning, not a guarantee</div>')
