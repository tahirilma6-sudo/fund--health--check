"""Fund Health Check. Run with:  python -m streamlit run app.py"""
import base64
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.optimize import minimize
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

API = "https://api.mfapi.in/mf"
TEAL, DEEP, RED, AMBER = "#0F8B8D", "#123C4A", "#D1495B", "#E09F3E"

st.set_page_config(page_title="Fund Health Check", page_icon="🩺", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, .stApp, button, input {font-family:Inter,'Segoe UI',sans-serif;}
.block-container {max-width:1100px; padding-top:3.5rem;}
h1.title {color:#10243A; font-size:2rem; margin:0; padding:0;}
.tag {color:#243B53; margin:2px 0 14px;}
.hero {background:linear-gradient(120deg,#10243A 45%,#08796F); color:#fff; border-radius:18px; padding:22px 28px;
  display:flex; gap:28px; align-items:center; flex-wrap:wrap; margin-bottom:12px;}
.hero h2 {color:#fff; font-size:1.4rem; padding:0; margin:0 0 6px;}
.hero small {opacity:.85;}
.card {background:#fff; border:1px solid #E2EAF0; border-radius:14px; padding:14px 16px; min-height:140px; margin-bottom:8px;}
.card .v {font-size:1.45rem; font-weight:700;}
.card small {color:#243B53;}
.credit {text-align:center; color:#243B53; margin-top:18px;}
[data-testid="stMetric"] {background:#fff; border:1px solid #E2EAF0; border-radius:14px; padding:14px 16px;}
</style>""", unsafe_allow_html=True)


def svg_img(svg, width):
    return f'<img width="{width}" alt="" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none" stroke="#28B6A8" stroke-width="3">'
        '<path d="M24 3l18 6v14c0 11-8 18-18 22C14 41 6 34 6 23V9z"/><path d="M16 32v-7M24 32V20M32 32V15"/></svg>')

PAGES = {"Dashboard": ":material/home:", "Reports": ":material/bar_chart:", "Insights": ":material/lightbulb:",
         "Settings": ":material/settings:", "About": ":material/info:"}
st.session_state.setdefault("page", "Dashboard")
prefs = st.session_state.setdefault("prefs", {"horizon": 5, "period": "1 year"})


def go_to(name):
    st.session_state["page"] = name


with st.sidebar:
    st.markdown(f"<div style='text-align:center'>{svg_img(LOGO, 64)}"
                "<div style='font-size:26px;font-weight:600'>Fund Health Check</div></div>", unsafe_allow_html=True)
    for name, icon in PAGES.items():
        st.button(name, icon=icon, on_click=go_to, args=(name,), width="stretch",
                  type="primary" if st.session_state["page"] == name else "secondary")
    st.markdown("<div style='text-align:center;margin-top:60px;font-size:13px'>Created by<br>"
                "<b style='color:#28B6A8'>Ilma Tahir</b></div>", unsafe_allow_html=True)
page = st.session_state["page"]

title = "Welcome to Fund Health Check!" if page == "Dashboard" else page
st.markdown(f'<h1 class="title">{title}</h1><p class="tag">Analyse. Understand. Grow.</p>', unsafe_allow_html=True)

if page == "About":
    def box(head, text, colour):
        with st.container(border=True):
            st.markdown(f'<h3 style="color:{colour} !important;font-size:1.2rem">{head}</h3>', unsafe_allow_html=True)
            st.markdown(text)

    box("🎯 How this app helps you", """
- **See your mix in one place:** how your funds have behaved together.
- **Understand risk in rupees:** how far your money fell in bad periods.
- **Find near-copies:** funds that rise and fall together.
- **Explore possibilities:** poor, middle and good cases for your goal.
- **Ask in simple words:** an AI helper explains your results.
""", "#08796F")
    box("💡 Why use it", """
- No login, bank details or passwords.
- Built on real past fund prices, not invented figures.
- Plain language for people without a finance background.
- Open about how numbers are worked out and where they can be wrong.
""", "#1D4ED8")
    box("⚠️ What you should NOT rely on it for", """
- **Buying, selling or switching** a fund. It is not investment advice.
- **Predicting prices or returns.** The past does not promise the future.
- **Tax, exit load or legal questions.** These are not calculated.
- **The health score as a rating.** It is our own untested rule.
- **AI answers without checking.** The AI can make mistakes.

Before a money decision, check official fund documents and speak to a SEBI-registered investment adviser.
""", "#B91C1C")
    box("🛠️ How it was made", """
- Built with **Python** and **Streamlit**.
- Fund prices from **MFapi.in**, a free community service.
- Finance methods for risk and simulations; **machine learning** for grouping funds, unusual days and risk forecasts.
- AI answers from a model running on **Groq**.
""", "#6D28D9")
    box("🔒 Your information", """
The app does not ask who you are and its code does not store your portfolio. If you use Ask AI, your question,
fund names and results are sent to Groq. A portfolio file you save stays on your device until you upload it again.
""", "#D97706")
    box("👩‍💻 Who, when and why", """
**Created by Ilma Tahir**, a second-year BSc Honours Computer Science student, in **December 2026**.

**Why:** to make mutual fund risk easier to understand, using computer science on real data.
""", "#08796F")
    st.stop()
if page == "Settings":
    periods = ["6 months", "1 year", "3 years", "5 years"]
    prefs["horizon"] = st.slider("In how many years will you need this money?", 1, 30, prefs["horizon"])
    prefs["period"] = st.selectbox("Default chart period", periods, index=periods.index(prefs["period"]))
    st.caption("Settings last until you close or refresh the app.")
    st.stop()


# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner="Searching funds…")
def search_funds(query):
    r = requests.get(f"{API}/search", params={"q": query}, timeout=20)
    r.raise_for_status()
    return {x["schemeName"]: x["schemeCode"] for x in r.json()}


@st.cache_data(ttl=3600, show_spinner="Getting fund history…")
def load_nav(code):
    r = requests.get(f"{API}/{code}", timeout=30)
    r.raise_for_status()
    rows = r.json().get("data", [])
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    nav = df[df["nav"] > 0].set_index("date")["nav"].sort_index()
    return nav[~nav.index.duplicated()]


# ---------- Helpers ----------
def rupees(x):
    s = str(int(round(abs(x))))
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
    return ("-" if x < 0 else "") + "₹" + (f"{head},{tail}" if head else tail)


def family_key(name):
    n = re.sub(r"\b(direct|regular|plan|option)\b", " ", name.lower())
    return re.sub(r"[^a-z0-9]", "", n)


def find_direct(name):
    """For a Regular plan, look for the matching Direct plan."""
    base = re.split(r"(?i)\bregular\b", name)[0].strip(" -(")
    for other, code in search_funds(base).items():
        if "direct" in other.lower() and family_key(other) == family_key(name):
            return other, code
    return None


def style(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)


@st.cache_data(show_spinner="Testing the machine learning model…", max_entries=20)
def forecast_risk(X, y, f):
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, random_state=42)
    ml_err, simple_err = [], []
    # Walk-forward test: always learn from the past, test on later data
    for past, later in TimeSeriesSplit(n_splits=5, gap=21).split(X):
        model.fit(X.iloc[past], y.iloc[past])
        ml_err.append(mean_absolute_error(y.iloc[later], model.predict(X.iloc[later])))
        simple_err.append(mean_absolute_error(y.iloc[later], X["vol21"].iloc[later]))
    wins = np.mean(ml_err) < np.mean(simple_err)
    model.fit(X, y)
    guess = model.predict(f.iloc[[-1]])[0] if wins else f["vol21"].iloc[-1]
    return ml_err, simple_err, wins, guess


# ---------- Step 1: your funds ----------
basket = st.session_state.setdefault("funds", {})  # name -> (code, amount)

if not basket and page == "Dashboard":
    st.markdown('<div class="hero"><div><h2>How healthy are your mutual funds?</h2>'
                'Get a health score, risk check and simple explanations.<br><b>Tap “Try a sample portfolio” below '
                'to see the full dashboard.</b></div></div>', unsafe_allow_html=True)
    for col, (head, body, colour) in zip(st.columns(3), [
            ("🛡️ Check risk", "See how far your money could fall.", "#08796F"),
            ("🔍 Spot near-copies", "Find funds that move alike.", "#6D28D9"),
            ("🔮 Explore futures", "See poor, middle and good cases.", "#D97706")]):
        col.markdown(f'<div class="card" style="border-top:4px solid {colour};min-height:90px">'
                     f'<div class="v" style="color:{colour}">{head}</div>{body}</div>', unsafe_allow_html=True)

with st.expander("Add or change your funds", expanded=not basket):
    query = st.text_input("Search a fund", placeholder="Example: Parag Parikh Flexi Cap")
    if len(query.strip()) >= 3:
        try:
            found = {n: c for n, c in search_funds(query.strip()).items() if "growth" in n.lower()}
        except requests.RequestException:
            found = {}
            st.error("The free data service is not responding. Try again in a minute.")
        if found:
            pick = st.selectbox("Choose the exact fund", sorted(found))
            amt = st.number_input("Its value today (₹)", 500, 100_000_000, 50_000, step=5000)
            if st.button("Add fund", type="primary", disabled=len(basket) >= 6 and pick not in basket):
                basket[pick] = (found[pick], amt)
                st.rerun()
        else:
            st.warning("No growth plan found. Try fewer words.")

if not basket:
    st.info("Add a fund above, or explore with a sample first. No login needed.")
    if st.button("Try a sample portfolio", type="primary"):
        try:
            for wanted in ("Parag Parikh Flexi Cap", "UTI Nifty 50 Index", "HDFC Flexi Cap"):
                for n, c in search_funds(wanted).items():
                    if "direct" in n.lower() and "growth" in n.lower():
                        basket[n] = (c, 50_000)
                        break
        except requests.RequestException:
            st.error("The free data service is not responding. Try again in a minute.")
        if basket:
            st.session_state["sample"] = True
            st.rerun()
    saved = st.file_uploader("Or open a portfolio you saved earlier", type="json")
    if saved:
        try:
            rows = json.load(saved)[:6]
            loaded = {str(n): (int(c), float(a)) for n, c, a in rows if 500 <= float(a) <= 1e8}
        except (ValueError, TypeError):
            loaded = {}
        if loaded:
            basket.update(loaded)
            st.rerun()
        st.error("That file could not be read.")
    st.stop()

with st.expander(f"Your funds ({len(basket)}): view, remove or save"):
    for n, (_, a) in list(basket.items()):
        c1, c2 = st.columns([6, 1])
        c1.write(f"**{rupees(a)}** in {n}")
        if c2.button("Remove", key=n):
            del basket[n]
            st.rerun()

    st.download_button("Save my portfolio for next time",
                       json.dumps([[n, c, a] for n, (c, a) in basket.items()]), "my_portfolio.json")

if st.session_state.get("sample"):
    st.warning("Sample portfolio: the amounts are made up for demonstration. Prices are from MFapi.in.")

# ---------- Shared calculations ----------
try:
    navs = {n: load_nav(c) for n, (c, _) in basket.items()}
except requests.RequestException:
    st.error("Could not get fund history. Try again in a minute.")
    st.stop()

prices = pd.concat(navs, axis=1, join="inner").dropna()
if len(prices) < 250:
    st.warning("These funds share less than about 1 year of history. Remove the newest fund.")
    st.stop()
prices = prices[prices.index >= prices.index[-1] - pd.DateOffset(years=5)]
amounts = pd.Series({n: a for n, (_, a) in basket.items()})[prices.columns]
total = amounts.sum()
# Portfolio path, as if the money had been split this way at the start
value = (prices / prices.iloc[0]).mul(amounts / total, axis=1).sum(axis=1)
fall = value / value.cummax() - 1
years = (value.index[-1] - value.index[0]).days / 365.25
yearly = value.iloc[-1] ** (1 / years) - 1

weekly = prices.resample("W-FRI").last().dropna()
weekly = weekly[weekly.index >= weekly.index[-1] - pd.DateOffset(years=3)].pct_change().dropna()
similarity = weekly.corr()
groups = {}
if len(basket) > 1:
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=0.10).fit_predict((1 - similarity).clip(lower=0))
    for n, label in zip(similarity.columns, labels):
        groups.setdefault(label, []).append(n)
else:
    groups = {0: list(similarity.columns)}

st.caption(f"Based on {value.index[0]:%d %b %Y} to {value.index[-1]:%d %b %Y}, "
           "the history all your funds share.")
if (pd.Timestamp.today() - value.index[-1]).days > 10:
    st.warning("At least one fund has not updated recently. It may be closed or merged.")


# ---------- Summary ----------
def show_summary():
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total value today", rupees(total))
    m2.metric("Past growth per year", f"{yearly:.1%}")
    m3.metric("Worst past fall", f"{fall.min():.1%}", help="Biggest drop from a high point")
    m4.metric("Different behaviours", f"{len(groups)} of {len(basket)}")
    notes = [f"In the worst past fall, {rupees(total)} would have dropped by about "
             f"{rupees(total * -fall.min())}."]
    biggest = amounts.idxmax()
    if amounts.max() / total > 0.5 and len(basket) > 1:
        notes.append(f"More than half your money is in one fund: {biggest}.")
    for g in groups.values():
        if len(g) > 1:
            notes.append("These move very much alike: " + "; ".join(g) + ".")
    for note in notes:
        st.info(note)
    st.subheader("How this mix moved")
    style(go.Figure(go.Scatter(x=value.index, y=value / value.iloc[-1] * total,
                               line=dict(color=TEAL), name="Value")))
    st.caption("Shows today's mix traced backwards. It is not your actual purchase history.")
    report = "\n".join(["Fund Health Check"] + [f"{rupees(a)}  {n}" for n, a in amounts.items()]
                       + [""] + notes + ["", "For learning only, not investment advice."])
    st.download_button("Download my summary", report, "fund_summary.txt")

# ---------- Near-copies ----------
def show_copies():
    if len(basket) < 2:
        st.info("Add one more fund to compare.")
    else:
        codes = [f"Fund {i + 1}" for i in range(len(similarity))]
        style(go.Figure(go.Heatmap(z=similarity.values * 100, x=codes, y=codes, zmin=0, zmax=100,
                                   colorscale="Teal", texttemplate="%{z:.0f}")))
        for code, n in zip(codes, similarity.columns):
            st.caption(f"{code}: {n}")
        st.write("Near 100 means they usually rise and fall together. Funds averaging above 90 "
                 "are grouped. This does not prove they hold the same shares.")

# ---------- Future simulation ----------
def show_futures():
    monthly = value.resample("ME").last().pct_change().dropna().to_numpy()
    if len(monthly) < 36:
        st.info("At least 3 years of shared history is needed for this.")
    else:
        c1, c2 = st.columns(2)
        horizon = c1.slider("Years from now", 1, 20, 5)
        sip = c2.number_input("Extra money added each month (₹)", 0, 1_000_000, 5000, step=1000)
        goal = c1.number_input("Your goal (₹)", 10_000, 1_000_000_000, 1_000_000, step=50_000)
        weaker = c2.slider("Assume returns are lower than the past by (% per year)", 0, 10, 4)

        # Block bootstrap: reuse random 6-month pieces of real history
        rng = np.random.default_rng(42)
        months, runs = horizon * 12, 3000
        starts = rng.integers(0, len(monthly) - 5, size=(runs, months // 6 + 1))
        idx = (starts[:, :, None] + np.arange(6)).reshape(runs, -1)[:, :months]
        returns = monthly[idx] - weaker / 1200
        paths = np.empty((runs, months + 1))
        paths[:, 0] = total
        for m in range(months):
            paths[:, m + 1] = paths[:, m] * (1 + returns[:, m]) + sip

        low, mid, high = np.percentile(paths, [10, 50, 90], axis=0)
        x = np.arange(months + 1) / 12
        fig = go.Figure()
        for y, label, colour in [(high, "Good case", TEAL), (mid, "Middle case", AMBER),
                                 (low, "Poor case", RED)]:
            fig.add_scatter(x=x, y=y, name=label, line=dict(color=colour, width=2))
        fig.add_hline(y=goal, line_dash="dot", annotation_text="Your goal")
        fig.update_xaxes(title="Years")
        style(fig, 380)
        a, b, c = st.columns(3)
        a.metric("Poor case", rupees(low[-1]))
        b.metric("Middle case", rupees(mid[-1]))
        c.metric("Good case", rupees(high[-1]))
        st.write(f"**{(paths[:, -1] >= goal).mean():.0%} of 3,000 simulations reached your goal.** "
                 f"You would put in {rupees(total + sip * months)} including today's value.")
        st.caption("This is a simulation, not a forecast. It only knows the past period above and "
                   "cannot foresee new kinds of crashes. One in ten runs did worse than the poor case.")

    # How often would this method have been right in the past?
    if len(monthly) >= 48:
        rng = np.random.default_rng(7)
        hits = []
        for t in range(36, len(monthly) - 11):
            past = monthly[:t]  # only what was known at that time
            starts = rng.integers(0, len(past) - 5, size=(2000, 2))
            sample = past[(starts[:, :, None] + np.arange(6)).reshape(2000, 12)]
            lo, hi = np.percentile(np.prod(1 + sample, axis=1), [10, 90])
            hits.append(lo <= np.prod(1 + monthly[t:t + 12]) <= hi)
        with st.expander("How reliable has this method been?"):
            st.write(f"In {len(hits)} past one-year tests, the real result fell between the poor "
                     f"and good cases **{sum(hits)} times**. A well-set range would manage about 8 in 10.")
            st.caption("The test periods overlap and are few, so treat this as a rough check. "
                       "It tests one-year ranges without your lower-return setting.")

# ---------- Plan cost ----------
def show_cost():
    regular = [n for n in basket if "direct" not in n.lower()]
    if not regular:
        st.success("All your funds show as Direct plans.")
    for n in regular:
        try:
            twin = find_direct(n)
            both = pd.concat([navs[n], load_nav(twin[1])], axis=1, join="inner").dropna() if twin else None
        except requests.RequestException:
            both = None
        if both is None or len(both) < 250:
            st.info(f"No matching Direct plan found for {n}.")
            continue
        both = both[both.index >= both.index[-1] - pd.DateOffset(years=3)]
        gap = both.iloc[-1] / both.iloc[0]
        st.write(f"**{n}**")
        st.write(f"{rupees(basket[n][1])} invested in {both.index[0]:%b %Y} would have ended "
                 f"**{rupees(basket[n][1] * (gap.iloc[1] - gap.iloc[0]))}** higher in the Direct plan.")
        st.caption(f"Compared with: {twin[0]}. Switching can cost tax and exit load.")

daily = value.pct_change().dropna()


# ---------- Quantitative finance ----------
def show_risk():
    safe = st.number_input("Assumed safe yearly return, such as a deposit (%)", 0.0, 12.0, 6.5) / 100
    vol = daily.std() * np.sqrt(252)
    downside = np.sqrt((np.minimum(daily - safe / 252, 0) ** 2).mean() * 252)
    excess = daily.mean() * 252 - safe
    month_moves = value.pct_change(21).dropna()
    cut = month_moves.quantile(0.05)
    a, b, c = st.columns(3)
    a.metric("Yearly ups and downs", f"{vol:.1%}", help="Volatility")
    b.metric("Reward for risk", f"{excess / vol:.2f}", help="Sharpe ratio. Higher is better.")
    c.metric("Reward for bad risk", f"{excess / downside:.2f}", help="Sortino ratio")
    st.write(f"In the worst 5% of past one-month periods, the loss was at least "
             f"**{rupees(total * max(-cut, 0))}**. Their average change was "
             f"**{month_moves[month_moves <= cut].mean():.1%}**.")
    try:
        found = search_funds("UTI Nifty 50 Index")
        code = next((c for n, c in found.items()
                     if "direct" in n.lower() and "growth" in n.lower()), None)
        if code:
            market = load_nav(code).pct_change()
            pair = pd.concat([daily, market], axis=1, join="inner").dropna()
            beta = pair.cov().iloc[0, 1] / pair.iloc[:, 1].var()
            alpha = 252 * ((pair.iloc[:, 0] - safe / 252).mean()
                           - beta * (pair.iloc[:, 1] - safe / 252).mean())
            st.write(f"**Beta {beta:.2f}:** when the Nifty 50 moved 1%, your mix typically moved "
                     f"about {beta:.2f}%. **Alpha {alpha:.1%}** a year is the return not explained by that.")
            st.caption("Nifty 50 is represented by a UTI index fund. It may not suit every fund type.")
    except requests.RequestException:
        st.info("Market comparison is unavailable right now.")

# ---------- Machine learning ----------
def show_forecast():
    f = pd.DataFrame({f"vol{w}": daily.rolling(w).std() for w in (5, 21, 63, 126)})
    f["ret21"] = daily.rolling(21).sum()
    f["fall"] = fall
    f = f.dropna()
    target = daily.rolling(21).std().shift(-21)
    train = f.join(target.rename("y")).dropna()
    if len(train) < 500:
        st.info("This needs more shared history (about 3 years).")
    else:
        X, y = train[f.columns], train["y"]
        ml_err, simple_err, wins, guess = forecast_risk(X, y, f)
        level = (y < guess).mean()
        word = "Calm" if level < 0.33 else "Normal" if level < 0.66 else "Stormy"
        st.metric("Risk weather, next 21 trading days", word)
        st.write(f"Average test error: ML **{np.mean(ml_err):.4f}**, simple rule **{np.mean(simple_err):.4f}**. "
                 + ("ML did better, so it is used." if wins else
                    "ML did not do better, so the simple rule is used."))
        st.caption("This estimates how bumpy it may be, not whether prices will rise or fall.")
    odd = IsolationForest(contamination=0.02, random_state=42).fit_predict(f[["vol5", "ret21"]]) == -1
    st.write(f"**Unusual behaviour detector:** {int(odd[-30:].sum())} of the last 30 trading days "
             "looked unusual compared with this history.")

# ---------- Optimisation ----------
def show_mix():
    if len(basket) < 2:
        st.info("Add at least 2 funds.")
    else:
        cov = prices.pct_change().dropna().cov().to_numpy() * 252
        now = (amounts / total).to_numpy()
        n_funds = len(now)
        best = minimize(lambda w: w @ cov @ w * 100, np.full(n_funds, 1 / n_funds),
                        bounds=[(0, 0.6)] * n_funds, method="SLSQP",
                        constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        if best.success:
            st.dataframe(pd.DataFrame({"Fund": prices.columns,
                                       "Your share": [f"{w:.0%}" for w in now],
                                       "Lowest-risk share": [f"{w:.0%}" for w in best.x]}),
                         hide_index=True)
            st.write(f"Past yearly ups and downs: yours **{np.sqrt(now @ cov @ now):.1%}**, "
                     f"this mix **{np.sqrt(best.x @ cov @ best.x):.1%}**.")
            st.caption("A study of past risk with at most 60% per fund. Not a suggestion to buy or sell. "
                       "Lower risk can also mean lower returns.")

# ---------- AI assistant (online, so visitors install nothing) ----------
def show_ai():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        key = None
    st.caption("Your question, fund names and these results are sent to Groq, an online AI service. "
               "Do not type personal details.")
    asked = st.session_state.get("asked", 0)
    with st.form("ask_form"):
        question = st.text_input("Ask in your own words, then press Enter",
                                 placeholder="Explain my risk simply", max_chars=300)
        sent = st.form_submit_button("Ask", type="primary")
    if not key:
        st.info("The AI helper is not switched on yet. All other features work.")
    elif sent and not question.strip():
        st.warning("Please type a question first.")
    elif sent and asked >= 10:
        st.warning("You have asked 10 questions in this visit. Refresh the page to continue.")
    elif sent:
        facts = (f"Total {rupees(total)}. Past yearly growth {yearly:.1%}. Worst fall {fall.min():.1%}. "
                 f"Yearly volatility {daily.std() * np.sqrt(252):.1%}. "
                 f"Funds: {', '.join(amounts.index)}. Similar groups: {list(groups.values())}.")
        rules = ("Explain in very simple words, under 150 words, using only these facts for numbers. "
                 "Never predict prices or advise buying or selling. Facts: " + facts)
        st.session_state.pop("answer", None)
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=60,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": "openai/gpt-oss-20b", "reasoning_effort": "low",
                                    "max_completion_tokens": 900,
                                    "messages": [{"role": "system", "content": rules},
                                                 {"role": "user", "content": question}]})
            if r.status_code == 429:
                st.warning("The free AI limit is used up for now. Please try later.")
            else:
                r.raise_for_status()
                st.session_state["answer"] = (question, r.json()["choices"][0]["message"]["content"])
                st.session_state["asked"] = asked + 1
        except requests.RequestException:
            st.warning("The AI service is not responding. All other features still work.")
    if "answer" in st.session_state:
        st.markdown(f"**You asked:** {st.session_state['answer'][0]}")
        st.success(st.session_state["answer"][1])
        st.caption("AI can make mistakes, and this answer is for the funds listed when you asked.")


# ---------- Pages ----------
def health_score():
    """Provisional score: our own simple, open rule. Not validated, not advice."""
    share = amounts / total
    effective = 1 / sum(share[g].sum() ** 2 for g in groups.values())
    parts = {"Diversification": min(effective / 3, 1) * 100,
             "Risk": float(np.clip((0.25 - daily.std() * np.sqrt(252)) / 0.20, 0, 1) * 100)}
    one_year = value.pct_change(252).dropna()
    parts["Consistency"] = float((one_year > 0).mean() * 100) if len(one_year) >= 250 else None
    score = None if None in parts.values() else round(sum(parts.values()) / 3)
    return score, parts


def dashboard():
    score, parts = health_score()
    if score is None:
        shown, head = "–", "Insufficient data"
        text = "About 2 years of shared history is needed for a score."
    else:
        shown = score
        head = ("✅ Looks steady on these checks" if score >= 70 else
                "⚠️ Worth a review" if score >= 45 else "❗ Needs attention")
        text = "Based on spread, past ups and downs, and how often one-year periods gained."
    arc = (score or 0) * 2.51
    gauge = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 120" font-family="sans-serif">'
             '<path d="M20 100A80 80 0 0 1 180 100" fill="none" stroke="#5b7083" stroke-width="16"/>'
             f'<path d="M20 100A80 80 0 0 1 180 100" fill="none" stroke="#28B6A8" stroke-width="16" stroke-dasharray="{arc} 999"/>'
             f'<text x="100" y="92" fill="white" font-size="36" font-weight="bold" text-anchor="middle">{shown}</text>'
             '<text x="100" y="114" fill="white" font-size="12" text-anchor="middle">out of 100</text></svg>')
    st.markdown(f'<div class="hero">{svg_img(gauge, 230)}<div style="flex:1 1 240px"><h2>{head}</h2>{text}<br>'
                '<small>Provisional score made for this app. Not a rating or advice.</small></div></div>',
                unsafe_allow_html=True)
    st.button("View Detailed Report →", type="primary", on_click=go_to, args=("Reports",))

    def level(x, words):
        return "Insufficient data" if x is None else words[0] if x >= 70 else words[1] if x >= 40 else words[2]

    vol = daily.std() * np.sqrt(252)
    cards = [("🧩 Diversification", level(parts["Diversification"], ["Good", "Fair", "Low"]),
              f"{len(groups)} different behaviour(s)", "#08796F"),
             ("🛡️ Risk level", level(parts["Risk"], ["Lower", "Moderate", "High"]),
              f"Yearly ups and downs {vol:.1%}", "#D97706"),
             ("📈 Consistency", level(parts["Consistency"], ["Strong", "Mixed", "Weak"]),
              "Share of past 1-year periods with a gain" if parts["Consistency"] is None else
              f"{parts['Consistency']:.0f}% of past 1-year periods gained", "#1D4ED8"),
             ("📅 Time horizon", f"{prefs['horizon']} years", "Your choice in Settings", "#6D28D9")]
    for col, (name, big, small, colour) in zip(st.columns(4), cards):
        col.markdown(f'<div class="card" style="border-top:4px solid {colour}">{name}'
                     f'<div class="v" style="color:{colour}">{big}</div><small>{small}</small></div>',
                     unsafe_allow_html=True)

    left, right = st.columns([2.2, 1])
    with left.container(border=True):
        st.subheader("Fund Trend")
        months = {"6 months": 6, "1 year": 12, "3 years": 36, "5 years": 60}
        pick = st.radio("Period", list(months), index=list(months).index(prefs["period"]), horizontal=True)
        part = value[value.index >= value.index[-1] - pd.DateOffset(months=months[pick])]
        line = part / value.iloc[-1] * total
        fig = go.Figure(go.Scatter(x=line.index, y=line, line=dict(color="#08796F", width=2.5),
                                   hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>"))
        fig.update_yaxes(title="Value (₹)")
        style(fig, 280)
        st.caption("Today's mix traced backwards, not your actual purchase history.")
    with right.container(border=True):
        st.subheader("★ Quick Tips")
        if amounts.max() / total > 0.5:
            st.write("More than half your money is in one fund. Check that you are comfortable with that.")
        if any(len(g) > 1 for g in groups.values()):
            st.write("Some funds move very much alike. See Insights.")
        st.write(f"In the worst past fall, your mix dropped {-fall.min():.1%}. Ask yourself if you could wait that out.")


if page == "Dashboard":
    dashboard()
elif page == "Reports":
    names = ["Summary", "Possible futures", "Risk scorecard", "ML risk forecast", "Lower-risk mix", "Plan cost"]
    for tab, show in zip(st.tabs(names), [show_summary, show_futures, show_risk, show_forecast, show_mix, show_cost]):
        with tab:
            show()
else:
    for tab, show in zip(st.tabs(["Near-copies", "Ask AI"]), [show_copies, show_ai]):
        with tab:
            show()

with st.expander("How are these numbers worked out?"):
    st.markdown("""
- **Health score (provisional):** the average of three marks out of 100.
  Diversification: 3 or more equally sized, differently behaving groups scores 100.
  Risk: yearly ups and downs of 5% or less scores 100, 25% or more scores 0.
  Consistency: the percentage of past one-year periods that gained.
  These cut-offs are our own choices and need expert testing.
- **Growth and falls:** from each fund's daily price history, mixed in your proportions.
- **Possible futures:** past six-month pieces reshuffled thousands of times.
- **Risk weather:** a machine learning model, used only if it beats a simple rule in past tests.
- **Near-copies:** funds whose weekly ups and downs match closely.
""")

st.divider()
st.caption("For learning only, not investment advice. Figures ignore taxes and exit loads. "
           "Data: MFapi.in, a free community service.")

