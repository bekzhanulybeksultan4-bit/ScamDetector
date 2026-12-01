import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Scam Detector", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
.main {max-width: 900px; padding-top: 2rem;}
.hero {padding: 1.4rem; border-radius: 18px; background: linear-gradient(120deg,#101f3c,#174b68); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin-bottom:.25rem;}
.hero p {color:#d9e8f5; margin:0;}
.small-note {color: #64748b; font-size: .88rem;}
div.stButton > button {border-radius: 10px; min-height: 3rem; font-weight: 650;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    data = pd.read_csv("messages.csv")
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0))
    ])
    pipe.fit(data["message"].astype(str), data["label"].astype(int))
    return pipe

model = load_model()

st.markdown("""
<div class="hero">
  <h1>🛡️ Scam Detector</h1>
  <p>Алаяқтық және фишинг хабарламаларын бастапқы тексеру</p>
</div>
""", unsafe_allow_html=True)

st.write("SMS, WhatsApp, Telegram немесе электрондық поштадан келген мәтінді төменге қойыңыз. Жеке деректеріңізді енгізбеңіз.")

message = st.text_area("Хабарлама мәтіні", height=155, placeholder="Мысалы: Сіз жүлде ұтып алдыңыз. Ақшаны алу үшін карта деректерін жіберіңіз...")
col1, col2 = st.columns([1, 1])
with col1:
    check = st.button("🔍 Хабарламаны тексеру", use_container_width=True, type="primary")
with col2:
    clear = st.button("Тазалау", use_container_width=True)

if clear:
    st.rerun()

suspicious_terms = [
    "құпиясөз", "құпия сөзіңіз", "cvv", "sms код", "растау код",
    "кодты жібер", "карта деректер", "картаңыздың нөмір",
    "ақша аудар", "алдын ала төлем", "комиссия төле",
    "ұтып алдыңыз", "тегін ақша", "шұғыл", "біржола бұғат",
    "жеке деректер", "жсн", "пароль", "логин"
]

if check:
    if not message.strip():
        st.warning("Алдымен хабарлама мәтінін енгізіңіз.")
    else:
        probability = float(model.predict_proba([message])[0][1])
        risk = round(probability * 100)
        links = re.findall(r'(?:https?://|www\\.)[^\\s]+', message, flags=re.IGNORECASE)
        found = [term for term in suspicious_terms if term in message.casefold()]

        st.divider()
        st.subheader("Талдау нәтижесі")
        if risk >= 50:
            st.error("⚠️ КҮМӘНДІ БОЛУЫ МҮМКІН")
            st.metric("Модель бағалаған қауіп көрсеткіші", f"{risk}%")
            st.progress(risk)
            st.warning("Сілтемені ашпаңыз, SMS-кодты, парольді, CVV/CVC кодты немесе карта деректерін ешкімге бермеңіз.")
        else:
            st.success("✅ Модель қауіп деңгейін төмен деп бағалады")
            st.metric("Модель бағалаған қауіп көрсеткіші", f"{risk}%")
            st.progress(risk)
            st.info("Бұл толық қауіпсіз деген кепілдік емес. Жіберушіні және сілтемені бәрібір тексеріңіз.")

        st.subheader("🔎 Күмәнді сөздер")
        if found:
            st.write(", ".join(f"`{x}`" for x in found))
        else:
            st.write("Алдын ала сөздер тізімінен күмәнді тіркес табылмады.")

        st.subheader("🔗 Табылған сілтемелер")
        if links:
            for link in links:
                st.code(link)
            st.warning("Сілтемелерді ашпаңыз. Домен атауын ресми сайтпен салыстырыңыз.")
        else:
            st.write("Мәтіннен URL пішіміндегі сілтеме табылмады.")

st.divider()
st.subheader("Қауіпсіздік ережелері")
st.markdown("""
- Банк қызметкері телефонмен немесе чатта SMS-кодты, PIN-кодты, CVV/CVC кодты сұрамауы керек.
- Күмәнді сілтемені ашпаңыз және белгісіз файлды жүктемеңіз.
- Ақша аудармас бұрын адамды басқа, бұрыннан белгілі байланыс арнасы арқылы тексеріңіз.
- Банкке қатысты мәселе болса, ресми қосымшадағы немесе картадағы нөмір арқылы банкке өзіңіз хабарласыңыз.
""")
st.caption("Оқу жобасы. Көрсетілген пайыз — шағын оқу деректерінде үйретілген модельдің бағасы, алаяқтықтың нақты ықтималдығы немесе қауіпсіздік кепілдігі емес.")
