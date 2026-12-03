"""
app.py — Simulasi Prediksi Kesuksesan Pemasaran Produk (Naive Bayes)

Aplikasi ini TIDAK melatih model. Model dimuat dari berkas pickle hasil
notebook Kelompok2_Naive_Bayes_Pemasaran.ipynb (model/model_naive_bayes.pkl).

Jalankan:  streamlit run app.py
"""

import math
import pickle
from fractions import Fraction
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PATH_MODEL = Path(__file__).parent / "model" / "model_naive_bayes.pkl"
WARNA = alt.Scale(domain=["Berhasil", "Tidak Berhasil"], range=["#2b6cb0", "#dd6b20"])

st.set_page_config(
    page_title="Simulasi Naive Bayes Pemasaran",
    page_icon=":material/analytics:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Memuat model
# ---------------------------------------------------------------------------
@st.cache_resource
def muat_model(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


if not PATH_MODEL.exists():
    st.error("Berkas model belum ada. Jalankan notebook **Kelompok2_Naive_Bayes_Pemasaran.ipynb** sampai selesai "
             f"agar terbentuk `{PATH_MODEL.relative_to(Path(__file__).parent)}`.")
    st.stop()

M = muat_model(PATH_MODEL)
FITUR, KELAS, DOMAIN = M["fitur"], M["kelas"], M["domain"]


# ---------------------------------------------------------------------------
# Fungsi prediksi (hanya memakai parameter dari pickle)
# ---------------------------------------------------------------------------
def skor(x: dict) -> dict:
    return {c: M["prior"][c] * math.prod(M["likelihood"][f][c][x[f]] for f in FITUR) for c in KELAS}


def posterior(x: dict) -> dict:
    s = skor(x)
    total = sum(s.values())
    return {c: s[c] / total for c in KELAS}


def prediksi(x: dict) -> str:
    s = skor(x)
    return max(s, key=s.get)


def fmt(v: float, pakai_pecahan: bool) -> str:
    return str(Fraction(v).limit_denominator(1000)) if pakai_pecahan else f"{v:.4f}"


def semua_kombinasi() -> pd.DataFrame:
    return pd.DataFrame([{"Iklan": i, "Harga": h} for i in DOMAIN["Iklan"] for h in DOMAIN["Harga"]])


# ---------------------------------------------------------------------------
# Sidebar: informasi model & tentang
# ---------------------------------------------------------------------------
st.sidebar.header("Model yang Dipakai")
st.sidebar.caption(f"`{PATH_MODEL.name}`")
st.sidebar.markdown(
    f"- Dibuat: **{M['dibuat']}**\n"
    f"- Metode: Naive Bayes kategorikal\n"
    f"- Laplace smoothing: **α = {M['alpha']:g}**\n"
    f"- Jumlah data latih: **{M['n_data']}**"
)
c1, c2 = st.sidebar.columns(2)
c1.metric("Akurasi latih", f"{M['evaluasi']['akurasi_latih']:.0%}")
c2.metric("Akurasi LOOCV", f"{M['evaluasi']['akurasi_loocv']:.0%}")
tampil_pecahan = st.sidebar.toggle("Tampilkan angka sebagai pecahan", value=True)
st.sidebar.caption("Untuk mengubah data atau α, edit notebook lalu jalankan ulang agar pickle diperbarui.")

st.sidebar.divider()
st.sidebar.header("Tentang")
st.sidebar.markdown(
    "**Pemodelan dan Simulasi**\n\n"
    "Kelompok 2\n\n"
    "Program Studi Informatika, FMIPA\n"
    "Universitas Udayana"
)
st.sidebar.markdown("[Repositori GitHub](https://github.com/juliarta99/tk2-naive-bayes-marketing-prediction.git)")

# ---------------------------------------------------------------------------
st.title("Simulasi Naive Bayes")
st.markdown("**Prediksi Kesuksesan Pemasaran Produk berdasarkan Iklan dan Harga**")

with st.expander("Cara menggunakan aplikasi"):
    st.markdown(
        "1. **Atur skenario pemasaran** pada tab **Simulasi Prediksi** dengan memilih status **Iklan** dan tingkat **Harga** produk.\n"
        "2. **Amati hasil prediksi** berupa kelas keputusan, nilai probabilitas posterior, dan interpretasi kecenderungan hasil pemasaran.\n"
        "3. **Gunakan simulasi batch** di bagian bawah tab pertama apabila ingin menguji dan mengunduh hasil prediksi untuk beberapa produk sekaligus.\n"
        "4. **Pelajari rincian model** melalui tab **Parameter Model** (prior dan likelihood) serta tab **Evaluasi** (peta kombinasi, LOOCV, dan sensitivitas alpha)."
    )

tab1, tab2, tab3 = st.tabs(["1 · Simulasi Prediksi", "2 · Parameter Model", "3 · Evaluasi"])

# ---------------------------------------------------------------------------
# Tab 1 — Simulasi
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Masukkan rencana pemasaran produk berikutnya")
    c1, c2 = st.columns(2)
    iklan = c1.radio(
        "Apakah produk diiklankan?",
        DOMAIN["Iklan"],
        horizontal=True,
        help="Pilih 'Ya' jika produk dipromosikan melalui kampanye iklan, atau 'Tidak' jika tanpa iklan.",
    )
    harga = c2.radio(
        "Tingkat harga produk",
        DOMAIN["Harga"],
        horizontal=True,
        help="Pilih kategori harga jual produk yang direncanakan (Rendah, Sedang, atau Tinggi).",
    )
    x = {"Iklan": iklan, "Harga": harga}
    s, post, pred = skor(x), posterior(x), prediksi(x)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Prediksi",
        pred,
        help="Kelas keputusan akhir yang dipilih berdasarkan nilai skor posterior terbesar.",
    )
    m2.metric(
        "P(Berhasil | X)",
        f"{post['Berhasil']:.2%}",
        help="Probabilitas posterior bahwa strategi pemasaran akan berhasil untuk kombinasi input terpilih.",
    )
    m3.metric(
        "P(Tidak Berhasil | X)",
        f"{post['Tidak Berhasil']:.2%}",
        help="Probabilitas posterior bahwa strategi pemasaran tidak berhasil untuk kombinasi input terpilih.",
    )

    if pred == "Berhasil":
        st.success(
            f"Peluang berhasil mencapai {post['Berhasil']:.2%}, sehingga rencana pemasaran ini cenderung berhasil."
        )
    else:
        st.warning(
            f"Peluang berhasil hanya {post['Berhasil']:.2%} (peluang tidak berhasil {post['Tidak Berhasil']:.2%}), "
            "sehingga rencana pemasaran ini cenderung tidak berhasil."
        )

    st.altair_chart(
        alt.Chart(pd.DataFrame({"Kelas": KELAS, "Probabilitas": [post[c] for c in KELAS]})).mark_bar().encode(
            x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Kelas:N", sort=KELAS, title=None),
            color=alt.Color("Kelas:N", scale=WARNA, legend=None),
            tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")],
        ).properties(height=130),
        width="stretch",
    )

    with st.expander("Langkah perhitungan", expanded=True):
        st.latex(r"P(C \mid X) \propto P(C)\cdot P(\text{Iklan}\mid C)\cdot P(\text{Harga}\mid C)")
        for c in KELAS:
            p0, p1, p2 = M["prior"][c], M["likelihood"]["Iklan"][c][iklan], M["likelihood"]["Harga"][c][harga]
            st.latex(
                rf"\text{{Skor({c})}} = {fmt(p0, tampil_pecahan)} \times {fmt(p1, tampil_pecahan)}"
                rf" \times {fmt(p2, tampil_pecahan)} = {fmt(s[c], tampil_pecahan)}"
            )
        st.latex(
            rf"P(\text{{Berhasil}}\mid X)=\frac{{{s['Berhasil']:.4f}}}{{{s['Berhasil']:.4f}+{s['Tidak Berhasil']:.4f}}}"
            rf"={post['Berhasil']:.4f}"
        )
        latih = pd.DataFrame(M["data_latih"])
        if latih[(latih["Iklan"] == iklan) & (latih["Harga"] == harga)].empty:
            st.info("Kombinasi ini tidak ada pada data latih. Prediksi dapat dibuat berkat Laplace smoothing.")

    st.divider()
    st.subheader("Prediksi beberapa produk sekaligus")
    batch = st.data_editor(
        pd.DataFrame({"Produk": ["Produk A", "Produk B"], "Iklan": ["Ya", "Tidak"], "Harga": ["Tinggi", "Sedang"]}),
        num_rows="dynamic", width="stretch", key="batch",
        column_config={f: st.column_config.SelectboxColumn(f, options=DOMAIN[f], required=True) for f in FITUR},
    ).dropna(subset=FITUR)
    if not batch.empty:
        hasil = batch.copy()
        hasil["P(Berhasil|X)"] = [posterior(r)["Berhasil"] for r in batch[FITUR].to_dict("records")]
        hasil["Prediksi"] = [prediksi(r) for r in batch[FITUR].to_dict("records")]
        st.dataframe(hasil.style.format({"P(Berhasil|X)": "{:.2%}"}), width="stretch", hide_index=True)
        st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 2 — Parameter model
# ---------------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Data latih")
        st.dataframe(pd.DataFrame(M["data_latih"]), width="stretch", hide_index=True)
    with c2:
        st.subheader("Preprocessing")
        for langkah in M["preprocessing"]:
            st.markdown(f"- {langkah}")

    st.subheader("Prior")
    st.dataframe(pd.DataFrame({"Kelas": KELAS, "n_C": [M["n_kelas"][c] for c in KELAS],
                               "P(C)": [fmt(M["prior"][c], tampil_pecahan) for c in KELAS]}),
                 width="stretch", hide_index=True)

    st.subheader("Likelihood")
    st.latex(r"P(x_i=v\mid C)=\frac{n(v,C)+\alpha}{n_C+\alpha\,|V_i|}")
    for f in FITUR:
        st.markdown(f"**Atribut {f}** (|V| = {len(DOMAIN[f])})")
        a, b = st.columns(2)
        a.caption("Frekuensi")
        a.dataframe(pd.DataFrame(M["frekuensi"][f]).loc[DOMAIN[f]], width="stretch")
        b.caption(f"Likelihood (α = {M['alpha']:g})")
        b.dataframe(pd.DataFrame(M["likelihood"][f]).loc[DOMAIN[f]].map(lambda v: fmt(v, tampil_pecahan)),
                    width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 — Evaluasi
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Peluang Berhasil untuk semua kombinasi")
    komb = semua_kombinasi()
    komb["P(Berhasil|X)"] = [posterior(r)["Berhasil"] for r in komb.to_dict("records")]
    komb["Prediksi"] = [prediksi(r) for r in komb[FITUR].to_dict("records")]
    enc = dict(x=alt.X("Harga:N", sort=DOMAIN["Harga"]), y=alt.Y("Iklan:N", sort=DOMAIN["Iklan"]))
    peta = alt.Chart(komb).mark_rect().encode(
        **enc, color=alt.Color("P(Berhasil|X):Q", scale=alt.Scale(scheme="blueorange", reverse=True, domain=[0, 1])))
    teks = alt.Chart(komb).mark_text(fontSize=14).encode(**enc, text=alt.Text("P(Berhasil|X):Q", format=".1%"))
    st.altair_chart((peta + teks).properties(height=200), width="stretch")

    st.subheader("Leave-One-Out Cross Validation")
    loo = pd.DataFrame(M["evaluasi"]["loocv"])
    st.dataframe(loo.style.format({"P(Berhasil|X)": "{:.4f}"}), width="stretch", hide_index=True)
    st.caption("Dengan hanya empat data, mengeluarkan satu data sudah cukup untuk menggeser prior dan likelihood, "
               "sehingga akurasi LOOCV jauh di bawah akurasi data latih.")

    st.subheader("Sensitivitas α (dihitung di notebook)")
    sens = pd.DataFrame(M["sensitivitas_alpha"]).melt("alpha", var_name="Kombinasi", value_name="P(Berhasil|X)")
    garis = alt.Chart(sens).mark_line(point=True).encode(
        x=alt.X("alpha:Q", scale=alt.Scale(type="log"), title="α (skala log)"),
        y=alt.Y("P(Berhasil|X):Q", scale=alt.Scale(domain=[0, 1]), title="P(Berhasil | X)"), color="Kombinasi:N")
    batas = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="grey").encode(y=alt.Y("y:Q", title=None))
    st.altair_chart((garis + batas).properties(height=320), width="stretch")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption("Simulasi Naive Bayes Pemasaran Produk | Kelompok 2 — Informatika, Universitas Udayana")