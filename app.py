import streamlit as st
from recommender import Recommender

# Page setup
st.set_page_config(page_title="E-Commerce Recommender", layout="centered")

st.title("🛒 E-Commerce Product Recommendation Engine")

# Load recommender
rec = Recommender("data/products.csv")

# Product list
product_list = rec.df["name"].tolist()

# UI: select product
selected_product = st.selectbox("Select a Product", product_list)

# Button
if st.button("Get Recommendations"):
    results = rec.recommend(selected_product)

    st.subheader("🔎 Recommended Products")

    if not results:
        st.warning("No recommendations found!")
    else:
        for r in results:
            st.write("-----")
            st.write(f"📦 **{r['name']}**")
            st.write(f"🏷️ Category: {r['category']}")
            st.write(f"📊 Similarity Score: {r['score']}")