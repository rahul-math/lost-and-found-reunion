import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Lost & Found Reunion", layout="wide")
st.title("Lost & Found Reunion")
st.caption("Multi-modal semantic search for lost items")

query_text = st.text_input("Describe your lost item", placeholder="e.g., gold wireless headphones with leather case")
uploaded = st.file_uploader("Upload item image (optional)", type=["png", "jpg", "jpeg"])
top_k = st.slider("Top K results", min_value=1, max_value=20, value=5)

if st.button("Search"):
    with st.spinner("Searching..."):
        files = {}
        data = {"query": query_text, "top_k": str(top_k)}
        if uploaded is not None:
            files["image"] = (uploaded.name, uploaded.getvalue(), uploaded.type)
        try:
            response = requests.post(f"{API_URL}/search/multimodal", data=data, files=files, timeout=120)
            response.raise_for_status()
            results = response.json().get("results", [])
        except requests.exceptions.ConnectionError:
            st.error(
                "API is not reachable at http://127.0.0.1:8000. "
                "Start backend first: uvicorn lost_found_reunion.api.main:app --reload --port 8000"
            )
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"Search request failed: {exc}")
            st.stop()

    if not results:
        st.warning("No matches found.")
    else:
        for result in results:
            cols = st.columns([1, 3])
            with cols[0]:
                if result.get("image_path"):
                    st.image(result["image_path"], use_column_width=True)
            with cols[1]:
                st.subheader(result["title"])
                st.write(
                    f"Score: **{result['score']:.2f}** | Category: **{result['category']}** | "
                    f"Brand: **{result.get('brand', 'N/A')}** | Price: **${result['price']}**"
                )
                st.write(f"Why matched: {result['explanation']}")
                st.code(result["item_id"])
