"""
Prototipe Streamlit - Topic Modelling Komentar YouTube GTA VI Setelah Rilis

Jalankan dari folder utama project:
    streamlit run app/streamlit_app.py
"""
import glob
import os
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.modeling import load_meta  # noqa: E402
from src.preprocessing import detect_language, preprocess_new_text  # noqa: E402

LANG_NAMES = {"en": "Inggris", "id": "Indonesia"}

st.set_page_config(page_title="Topik Komentar GTA VI", layout="wide")

# ---------------------------------------------------------------------------
# UI THEME - Soft Dark Miami Sunset (visual-only styling)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
      --bg-main: #101522;
      --bg-sidebar: #151c2c;
      --bg-card: #202a3b;
      --bg-card-2: #273347;
      --pink: #d99ab3;
      --pink-soft: #e5b2c5;
      --purple: #a99acb;
      --teal: #83c5bd;
      --blue: #91abc9;
      --text-main: #f1f2f6;
      --text-muted: #b3bdcc;
      --border: rgba(174, 164, 198, .22);
    }
    .stApp {
      background:
        radial-gradient(ellipse at 78% 0%, rgba(174, 112, 151, .20), transparent 34%),
        radial-gradient(ellipse at 15% 10%, rgba(112, 126, 166, .16), transparent 36%),
        linear-gradient(135deg, #101522 0%, #171b2b 52%, #111827 100%);
      color: var(--text-main);
    }
    [data-testid="stHeader"] { background: rgba(16, 21, 34, .72); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #1a2032 0%, #171d2c 58%, #202238 100%);
      border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child { background: transparent; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1600px; }
    h1, h2, h3 { color: #f3edf4 !important; letter-spacing: -.025em; }
    h1 { font-weight: 750 !important; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: var(--text-muted); }
    [data-testid="stMetric"] {
      background: linear-gradient(145deg, rgba(43, 55, 76, .92), rgba(31, 39, 57, .92));
      border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
      box-shadow: 0 8px 24px rgba(0,0,0,.12);
    }
    [data-testid="stMetricLabel"] { color: #c2c7d5 !important; }
    [data-testid="stMetricValue"] { color: #f5eff5 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
      gap: 8px; border-bottom: 1px solid var(--border);
    }
    [data-testid="stTabs"] button[role="tab"] {
      background: rgba(37, 46, 66, .76); border: 1px solid var(--border);
      border-radius: 12px 12px 0 0; padding: 10px 18px; color: #c6c7d5;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
      background: linear-gradient(120deg, rgba(178, 119, 151, .32), rgba(129, 119, 163, .28));
      color: #fff1f6; border-color: rgba(217,154,179,.55);
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
      border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    }
    div[data-testid="stExpander"] {
      background: rgba(32, 42, 59, .72); border: 1px solid var(--border); border-radius: 14px;
    }
    .stButton > button, .stDownloadButton > button {
      background: linear-gradient(110deg, #b77e9b, #8f83b2); color: #fff;
      border: 1px solid rgba(235, 204, 220, .25); border-radius: 10px;
      font-weight: 650; transition: .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
      border-color: #e5b2c5; color: #fff; filter: brightness(1.06);
    }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
      background: rgba(32, 42, 59, .9); border-color: var(--border); border-radius: 10px;
    }
    [data-testid="stFileUploader"] section {
      background: rgba(32, 42, 59, .55); border: 1px dashed rgba(174,164,198,.42); border-radius: 14px;
    }
    hr { border-color: var(--border); }
    @media (max-width: 900px) { .block-container { padding-left: 1rem; padding-right: 1rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)



# ---------------------------------------------------------------------------
# Memuat model dan data (di-cache agar tidak dimuat ulang setiap klik)
# ---------------------------------------------------------------------------
def available_langs():
    return [l for l in ("en", "id") if os.path.exists(os.path.join(ROOT, "models", l, "meta.json"))]


@st.cache_resource(show_spinner="Memuat model...")
def load_bundle(lang):
    d = os.path.join(ROOT, "models", lang)
    meta = load_meta(d)
    docs = pd.read_csv(os.path.join(d, "docs_clusters.csv"))
    docs["text_clean"] = docs["text_clean"].fillna("")
    bundle = {"meta": meta, "docs": docs, "dir": d, "model": None, "vectorizer": None}
    if meta["method"] == "bertopic":
        from bertopic import BERTopic

        bundle["model"] = BERTopic.load(os.path.join(d, "bertopic"),
                                        embedding_model=load_encoder(meta["embedding_model"]))
    else:
        bundle["model"] = joblib.load(os.path.join(d, "model.joblib"))
    if os.path.exists(os.path.join(d, "vectorizer.joblib")):
        bundle["vectorizer"] = joblib.load(os.path.join(d, "vectorizer.joblib"))
    # indeks TF-IDF untuk mencari komentar yang mirip
    search_vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
    bundle["search_vec"] = search_vec
    bundle["search_X"] = search_vec.fit_transform(docs["text_clean"])
    return bundle


@st.cache_resource(show_spinner="Memuat model embedding (sekali saja)...")
def load_encoder(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def predict(bundle, texts_light, texts_clean):
    """Mengembalikan label cluster untuk daftar teks baru, sesuai metode model final."""
    meta, model, vec = bundle["meta"], bundle["model"], bundle["vectorizer"]
    method, rep = meta["method"], meta["representation"]
    if method == "bertopic":
        emb = load_encoder(meta["embedding_model"]).encode(texts_light, normalize_embeddings=True)
        topics, _ = model.transform(texts_clean, emb)
        return np.asarray(topics)
    if rep == "embedding":
        emb = load_encoder(meta["embedding_model"]).encode(texts_light, normalize_embeddings=True)
        return model.predict(emb)
    X = vec.transform(texts_clean)
    if method == "lda":
        return model.transform(X).argmax(axis=1)
    return model.predict(X)


def cluster_name(meta, c):
    if int(c) == -1:
        return "Outlier / tidak masuk topik mana pun"
    return meta["cluster_names"].get(str(int(c)), f"Cluster {c}")


def similar_comments(bundle, text_clean, cluster, n=3):
    docs = bundle["docs"]
    q = bundle["search_vec"].transform([text_clean])
    sims = cosine_similarity(q, bundle["search_X"]).ravel()
    mask = (docs["cluster"].values == cluster)
    if mask.sum() == 0:
        mask = np.ones(len(docs), dtype=bool)
    idx = np.where(mask)[0][np.argsort(-sims[mask])[:n]]
    return docs.iloc[idx][["text", "like_count"]]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
langs = available_langs()
st.sidebar.title("GTA VI Topic Explorer")
if not langs:
    st.error("Belum ada model di folder models/. Jalankan notebook 04 terlebih dahulu.")
    st.stop()
lang = st.sidebar.radio("Bahasa komentar", langs, format_func=lambda l: LANG_NAMES[l])
bundle = load_bundle(lang)
meta, docs = bundle["meta"], bundle["docs"]
st.sidebar.markdown(
    f"**Model:** {meta.get('config', meta['method'])}  \n"
    f"**Jumlah topik:** {len(meta['top_words'])}  \n"
    f"**Jumlah komentar:** {meta['n_docs']:,}"
)
st.sidebar.caption("Data: komentar YouTube tentang GTA VI yang ditulis setelah rilis (19 Nov 2026).")

st.title("Topik Pembicaraan Penonton YouTube tentang GTA VI Setelah Rilis")
tab_dash, tab_eval, tab_pred, tab_upload, tab_about = st.tabs(
    ["Dashboard topik", "Evaluasi", "Prediksi teks", "Upload file", "Tentang"]
)

# ---------------------------------------------------------------------------
# Tab 3 - dashboard
# ---------------------------------------------------------------------------
with tab_dash:
    d = docs.copy()
    d["topik"] = d["cluster"].apply(lambda c: cluster_name(meta, c))
    valid = d[d["cluster"] != -1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Komentar", f"{len(d):,}")
    c2.metric("Topik", len(meta["top_words"]))
    c3.metric("Outlier", f"{(d['cluster'] == -1).mean() * 100:.1f}%")

    st.subheader("Ukuran tiap topik")
    sizes = valid["topik"].value_counts().rename_axis("topik").reset_index(name="jumlah")
    st.altair_chart(alt.Chart(sizes).mark_bar().encode(
        x="jumlah:Q", y=alt.Y("topik:N", sort="-x"), tooltip=["topik", "jumlah"]), width="stretch")

    st.subheader("Topik mana yang paling disetujui penonton?")
    likes = pd.DataFrame(meta["likes"])
    likes["topik"] = likes["cluster"].apply(lambda c: cluster_name(meta, c))
    st.caption("Rasio = bagian likes / bagian jumlah komentar. Rasio > 1 berarti topik mendapat bagian likes "
               "lebih besar daripada bagian komentarnya (lebih disetujui penonton).")
    rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
    bars = alt.Chart(likes).mark_bar(color="#e07b39").encode(
        x=alt.X("rasio_likes_vs_komentar:Q", title="rasio likes vs komentar"), y=alt.Y("topik:N", sort="-x"),
        tooltip=["topik", "jumlah_komentar", alt.Tooltip("rasio_likes_vs_komentar:Q", format=".2f")])
    st.altair_chart(bars + rule, width="stretch")
    cols = [c for c in ["topik", "jumlah_komentar", "pct_komentar", "pct_likes", "rasio_likes_vs_komentar",
                        "pct_disukai", "pct_likes_10plus", "mean_likes"] if c in likes.columns]
    st.dataframe(likes[cols].round(2), width="stretch", hide_index=True)

    st.subheader("Peta topik 2D")
    sample = d.sample(min(len(d), 5000), random_state=1)
    sample["teks"] = sample["text"].str.slice(0, 120)
    st.altair_chart(alt.Chart(sample).mark_circle(size=12, opacity=0.6).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), color=alt.Color("topik:N"),
        tooltip=["topik", "teks", "like_count"]).interactive(), width="stretch")

    if "video_type" in d and d["video_type"].notna().any():
        st.subheader("Komposisi topik per jenis video (%)")
        ct = pd.crosstab(valid["topik"], valid["video_type"], normalize="columns") * 100
        st.dataframe(ct.round(1), width="stretch")

    st.subheader("Kata kunci dan word cloud tiap topik")
    for c in sorted(meta["top_words"], key=int):
        with st.expander(f"{cluster_name(meta, c)}  ({(d['cluster'] == int(c)).sum():,} komentar)"):
            left, right = st.columns([1, 1])
            with left:
                st.markdown("**Kata kunci:** " + ", ".join(meta["top_words"][c]))
                st.markdown("**Contoh komentar:**")
                for t in meta["representative_docs"].get(c, [])[:5]:
                    st.markdown(f"- {t[:200]}")
            with right:
                wc = os.path.join(bundle["dir"], "wordclouds", f"{c}.png")
                if os.path.exists(wc):
                    st.image(wc)

# ---------------------------------------------------------------------------
# Tab 4 - evaluasi
# ---------------------------------------------------------------------------
def _best_row(frame, metric, highest=True):
    """Ambil baris terbaik untuk metrik yang sudah tersedia; tidak menghitung ulang evaluasi."""
    if metric not in frame.columns:
        return None
    values = pd.to_numeric(frame[metric], errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return None
    idx = valid.idxmax() if highest else valid.idxmin()
    return frame.loc[idx]


def _fmt_value(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render_scenario_interpretation(key, frame):
    """Menjelaskan hasil tabel skenario berdasarkan nilai yang sudah tersimpan."""
    if frame.empty:
        return

    st.markdown("**Interpretasi hasil**")

    if key == "s1":
        label_col = "variasi"
        coherence = _best_row(frame, "coherence_cv", highest=True)
        silhouette = _best_row(frame, "silhouette", highest=True)
        dbi = _best_row(frame, "davies_bouldin", highest=False)
        baseline = frame[frame[label_col].astype(str).str.contains("baseline", case=False, na=False)] if label_col in frame else pd.DataFrame()
        parts = []
        if coherence is not None:
            parts.append(f"Nilai coherence tertinggi diperoleh pada variasi **{coherence[label_col]}** ({_fmt_value(coherence['coherence_cv'])}). Ini menunjukkan kata-kata dalam topik pada variasi tersebut relatif lebih mudah membentuk tema yang koheren.")
        if silhouette is not None:
            parts.append(f"Silhouette tertinggi terdapat pada **{silhouette[label_col]}** ({_fmt_value(silhouette['silhouette'])}). Namun nilainya masih dekat dengan nol, sehingga pemisahan antarkelompok belum kuat.")
        if dbi is not None:
            parts.append(f"Davies-Bouldin terendah terdapat pada **{dbi[label_col]}** ({_fmt_value(dbi['davies_bouldin'])}); nilai yang lebih rendah mengindikasikan kelompok yang relatif lebih kompak dan terpisah.")
        if not baseline.empty and "coherence_cv" in baseline:
            b = baseline.iloc[0]
            parts.append(f"Sebagai pembanding, baseline lengkap menghasilkan coherence {_fmt_value(b['coherence_cv'])} dan topic diversity {_fmt_value(b.get('topic_diversity', float('nan')))}. Artinya, perubahan preprocessing memberi kompromi antar-metrik; tidak ada satu variasi yang otomatis unggul pada seluruh aspek.")
        st.info(" ".join(parts))
        st.caption("Makna metrik: Silhouette semakin tinggi semakin baik; Davies-Bouldin semakin rendah semakin baik; Coherence dan Topic Diversity semakin tinggi semakin baik.")

    elif key == "s2":
        label_col = "representasi"
        sil = _best_row(frame, "silhouette", highest=True)
        dbi = _best_row(frame, "davies_bouldin", highest=False)
        coh = _best_row(frame, "coherence_cv", highest=True)
        ch = _best_row(frame, "calinski_harabasz", highest=True)
        parts = []
        if sil is not None:
            parts.append(f"**{sil[label_col]}** memperoleh Silhouette tertinggi ({_fmt_value(sil['silhouette'])}), yang berarti pemisahan cluster secara geometris relatif lebih baik dibanding representasi lain pada pengujian ini.")
        if dbi is not None:
            parts.append(f"Davies-Bouldin terendah diperoleh **{dbi[label_col]}** ({_fmt_value(dbi['davies_bouldin'])}), sehingga menurut metrik ini cluster-nya relatif lebih kompak dan terpisah.")
        if coh is not None:
            parts.append(f"Sementara itu, **{coh[label_col]}** memiliki coherence tertinggi ({_fmt_value(coh['coherence_cv'])}). Ini menunjukkan kualitas keterkaitan kata dalam topik lebih baik, meskipun belum tentu pemisahan cluster-nya paling baik.")
        if ch is not None:
            parts.append(f"Calinski-Harabasz tertinggi juga diperoleh **{ch[label_col]}** ({_fmt_value(ch['calinski_harabasz'])}), mendukung hasil pemisahan cluster menurut metrik tersebut.")
        st.info(" ".join(parts) + " Karena setiap representasi unggul pada aspek berbeda, pemilihan fitur perlu mempertimbangkan keseimbangan kualitas cluster, koherensi topik, dan waktu komputasi.")
        st.caption("Makna metrik: Silhouette dan Calinski-Harabasz semakin tinggi semakin baik; Davies-Bouldin semakin rendah semakin baik; Coherence dan Topic Diversity semakin tinggi semakin baik.")

    elif key == "s3":
        label_col = "algoritma"
        sil = _best_row(frame, "silhouette", highest=True)
        dbi = _best_row(frame, "davies_bouldin", highest=False)
        coh = _best_row(frame, "coherence_cv", highest=True)
        diversity = _best_row(frame, "topic_diversity", highest=True)
        parts = []
        if sil is not None:
            parts.append(f"Silhouette tertinggi diperoleh **{sil[label_col]}** ({_fmt_value(sil['silhouette'])}), yang menunjukkan pemisahan cluster paling baik menurut metrik ini pada skenario yang diuji.")
        if dbi is not None:
            parts.append(f"Davies-Bouldin terendah diperoleh **{dbi[label_col]}** ({_fmt_value(dbi['davies_bouldin'])}), yang menunjukkan kekompakan dan jarak antarkelompok relatif lebih baik.")
        if coh is not None:
            parts.append(f"Coherence tertinggi diperoleh **{coh[label_col]}** ({_fmt_value(coh['coherence_cv'])}), sedangkan topic diversity tertinggi diperoleh **{diversity[label_col]}** ({_fmt_value(diversity['topic_diversity']) if diversity is not None else 'tidak tersedia'}). Kedua metrik ini menilai kualitas topik dari sisi yang berbeda.")
        if "outlier_pct" in frame.columns:
            outlier = pd.to_numeric(frame["outlier_pct"], errors="coerce")
            if outlier.notna().any():
                min_out = frame.loc[outlier.idxmin()]
                parts.append(f"Persentase outlier terendah adalah {_fmt_value(min_out['outlier_pct'], 1)}% pada **{min_out[label_col]}**. Perlu diperhatikan bahwa jumlah topik dan outlier juga memengaruhi kemudahan interpretasi hasil.")
        st.info(" ".join(parts) + " Dengan demikian, algoritma tidak sebaiknya dipilih dari satu metrik saja. Pertimbangkan kualitas pemisahan, koherensi, keragaman topik, jumlah outlier, dan waktu proses secara bersamaan.")
        st.caption("Silhouette, Calinski-Harabasz, Coherence, dan Topic Diversity: semakin tinggi semakin baik. Davies-Bouldin dan outlier: semakin rendah semakin baik.")

    elif key == "s4":
        score = _best_row(frame, "skor_gabungan", highest=True)
        sil = _best_row(frame, "kmeans_silhouette", highest=True)
        coherence = _best_row(frame, "kmeans_coherence_cv", highest=True)
        if score is not None:
            st.info(f"Berdasarkan **skor_gabungan** yang tersimpan pada hasil eksperimen, jumlah cluster **k = {int(score['k'])}** memperoleh skor tertinggi ({_fmt_value(score['skor_gabungan'])}). Ini merupakan kandidat terbaik menurut kombinasi kriteria yang digunakan dalam eksperimen, bukan bukti bahwa jumlah cluster tersebut paling baik untuk semua metrik.")
        parts = []
        if sil is not None:
            parts.append(f"Silhouette K-Means tertinggi pada tabel terdapat pada k = {int(sil['k'])} ({_fmt_value(sil['kmeans_silhouette'])}).")
        if coherence is not None:
            parts.append(f"Coherence K-Means tertinggi terdapat pada k = {int(coherence['k'])} ({_fmt_value(coherence['kmeans_coherence_cv'])}).")
        if parts:
            st.write(" ".join(parts) + " Perbedaan nilai ini menunjukkan bahwa pemilihan k melibatkan kompromi antara struktur cluster dan keterbacaan topik. Gunakan skor gabungan bersama pemeriksaan kata kunci serta contoh komentar untuk menetapkan jumlah topik akhir.")
        st.caption("Inertia yang lebih rendah menunjukkan total jarak dalam cluster lebih kecil, tetapi biasanya turun ketika k bertambah; karena itu inertia tidak digunakan sendirian untuk memilih k.")

with tab_eval:
    ev = meta.get("evaluation")
    if ev:
        st.subheader("Evaluasi model final")
        cols = st.columns(4)
        metric_labels = [
            ("silhouette", "Silhouette"),
            ("davies_bouldin", "Davies-Bouldin"),
            ("coherence_cv", "Coherence c_v"),
            ("topic_diversity", "Topic diversity"),
        ]
        for col, (key_metric, label) in zip(cols, metric_labels):
            if ev.get(key_metric) is not None:
                col.metric(label, f"{ev[key_metric]:.3f}")
        st.caption("Silhouette mengukur kedekatan dokumen dengan cluster-nya dibanding cluster lain (lebih tinggi lebih baik). Davies-Bouldin mengukur kemiripan antarkelompok (lebih rendah lebih baik). Coherence menilai keterkaitan kata dalam topik, sedangkan Topic Diversity mengukur keragaman kata antartopik (keduanya lebih tinggi lebih baik).")

    st.subheader("Hasil skenario pengujian")
    st.write("Bagian ini merangkum eksperimen untuk memahami pengaruh preprocessing, representasi fitur, algoritma, dan jumlah cluster terhadap kualitas hasil pengelompokan topik.")
    titles = {"s1": "Skenario 1 - Variasi preprocessing", "s2": "Skenario 2 - Ekstraksi fitur",
              "s3": "Skenario 3 - Algoritma", "s4": "Skenario 4 - Jumlah cluster"}
    found = False
    for key, title in titles.items():
        files = sorted(glob.glob(os.path.join(ROOT, "results", f"{key}_*_{lang}.csv")))
        figs = sorted(glob.glob(os.path.join(ROOT, "results", "figures", f"{key}_*_{lang}.png")))
        if files or figs:
            found = True
            st.markdown(f"#### {title}")
            for f in figs:
                st.image(f)
            for f in files:
                scenario_df = pd.read_csv(f)
                st.dataframe(scenario_df.round(3), width="stretch", hide_index=True)
                render_scenario_interpretation(key, scenario_df)
    if not found:
        st.info("Belum ada hasil skenario. Jalankan notebook 03 untuk bahasa ini.")

# ---------------------------------------------------------------------------
# Tab 1 - prediksi satu teks
# ---------------------------------------------------------------------------
with tab_pred:
    example = ("The story is great but the game keeps crashing on my PS5" if lang == "en"
               else "grafisnya keren banget tapi harganya mahal, nunggu versi pc aja")
    text = st.text_area("Tulis komentar tentang GTA VI", value=example, height=110)
    if st.button("Tentukan topik", type="primary"):
        light, clean = preprocess_new_text(text, lang)
        detected = detect_language(text)
        if detected in ("en", "id") and detected != lang:
            st.warning(f"Teks ini terdeteksi berbahasa {LANG_NAMES[detected]}, sedangkan model yang dipilih "
                       f"{LANG_NAMES[lang]}. Ganti bahasa di sidebar untuk hasil yang lebih tepat.")
        if not clean.strip():
            st.error("Setelah preprocessing, tidak ada kata bermakna yang tersisa. Coba komentar yang lebih panjang.")
        else:
            try:
                c = int(predict(bundle, [light], [clean])[0])
            except Exception as e:  # mis. model embedding gagal diunduh
                st.error(f"Gagal memprediksi: {e}")
                st.stop()
            st.subheader(f"Topik: {cluster_name(meta, c)}")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("**Teks setelah preprocessing**")
                st.code(clean)
                if c != -1:
                    st.markdown("**Kata kunci topik**")
                    st.write(", ".join(meta["top_words"].get(str(c), [])))
                    row = next((r for r in meta["likes"] if r["cluster"] == c), None)
                    if row and "rasio_likes_vs_komentar" in row:
                        st.metric("Rasio likes topik ini (> 1 = lebih disetujui)",
                                  f"{row['rasio_likes_vs_komentar']:.2f}")
            with col2:
                wc = os.path.join(bundle["dir"], "wordclouds", f"{c}.png")
                if os.path.exists(wc):
                    st.image(wc, caption="Word cloud topik")
            st.markdown("**Komentar yang paling mirip di topik ini**")
            st.dataframe(similar_comments(bundle, clean, c), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2 - upload file
# ---------------------------------------------------------------------------
with tab_upload:
    st.write("Upload file CSV yang punya satu kolom berisi teks komentar.")
    up = st.file_uploader("File CSV", type=["csv"])
    if up is not None:
        data = pd.read_csv(up)
        col = st.selectbox("Kolom teks", data.columns)
        if st.button("Proses file", type="primary"):
            texts = data[col].fillna("").astype(str).tolist()
            pre = [preprocess_new_text(t, lang) for t in texts]
            ok = [i for i, (_, c) in enumerate(pre) if c.strip()]
            labels = np.full(len(texts), -2)
            if ok:
                labels[ok] = predict(bundle, [pre[i][0] for i in ok], [pre[i][1] for i in ok])
            out = data.copy()
            out["topik_id"] = labels
            out["topik"] = [("(teks terlalu pendek)" if l == -2 else cluster_name(meta, l)) for l in labels]
            st.dataframe(out[[col, "topik"]], width="stretch", hide_index=True)
            dist = out["topik"].value_counts().rename_axis("topik").reset_index(name="jumlah")
            st.altair_chart(alt.Chart(dist).mark_bar().encode(
                x="jumlah:Q", y=alt.Y("topik:N", sort="-x")), width="stretch")
            st.download_button("Download hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                               "hasil_topik.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 5 - tentang
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(
        "Prototipe Final Project mata kuliah **Text Mining**, Sains Data ITS.  \n"
        "Kategori: **Text Clustering / Topic Modelling**.\n\n"
        "**Alur:** scraping komentar YouTube (YouTube Data API v3) -> preprocessing (case folding, cleaning, "
        "normalisasi slang, stopword removal, stemming/lemmatization) -> representasi teks (BoW, TF-IDF, "
        "sentence embeddings) -> clustering (K-Means, LDA, BERTopic) -> evaluasi (silhouette, DBI, coherence)."
    )
    log_path = os.path.join(ROOT, "data", "raw", "scrape_log.csv")
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
        st.markdown(f"**Periode scraping:** {log['scraped_at'].min()[:10]} s/d {log['scraped_at'].max()[:10]}")
        st.markdown("**Sumber video:**")
        st.dataframe(log[["title", "channel", "video_type", "kept_after_release"]].rename(
            columns={"kept_after_release": "komentar"}), width="stretch", hide_index=True)
    st.markdown("**Anggota kelompok:** (isi nama dan NRP)")
