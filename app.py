import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Text Similarity Analyzer",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>

.stApp{
    background:#f5f7fb;
}

.main-title{
    text-align:center;
    font-size:42px;
    font-weight:700;
    color:#1f2937;
}

.subtitle{
    text-align:center;
    color:#6b7280;
    margin-bottom:30px;
}

.metric-card{
    background:white;
    padding:20px;
    border-radius:15px;
    text-align:center;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}

.result-card{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}

textarea{
    border-radius:10px !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='main-title'>📊 Text Similarity Analyzer</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Natural Language Processing based Text Comparison System</div>",
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    text1 = st.text_area(
        "Document 1",
        height=250,
        placeholder="Enter first document..."
    )

with col2:
    text2 = st.text_area(
        "Document 2",
        height=250,
        placeholder="Enter second document..."
    )

st.write("")

if st.button("Analyze Similarity", use_container_width=True):

    if text1 and text2:

        vectorizer = TfidfVectorizer()

        tfidf = vectorizer.fit_transform([text1, text2])

        similarity = cosine_similarity(
            tfidf[0:1],
            tfidf[1:2]
        )[0][0]

        score = round(similarity * 100, 2)

        st.markdown("---")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Similarity Score",
                f"{score}%"
            )

        with c2:
            st.metric(
                "Words in Doc 1",
                len(text1.split())
            )

        with c3:
            st.metric(
                "Words in Doc 2",
                len(text2.split())
            )

        st.progress(score/100)

        if score >= 80:
            st.success("Highly Similar Documents")
        elif score >= 50:
            st.warning("Moderately Similar Documents")
        else:
            st.error("Low Similarity Documents")

    else:
        st.warning("Please enter both documents.")

st.markdown("---")
st.caption("NLP Project | TF-IDF + Cosine Similarity | Streamlit Dashboard")