"""A minimal UI for the capstone. Run it with:  streamlit run ui/app.py --server.port 8501
It needs the API running:                       uvicorn src.api.main:app --port 8000"""
import httpx
import streamlit as st

API_URL = "http://localhost:8000/ask"

st.title("Capstone Q&A")
question = st.text_input("Your question")

if st.button("Ask") and question:
    placeholder = st.empty()
    answer = ""
    try:
        with httpx.stream("POST", API_URL, json={"question": question}, timeout=60) as r:
            if r.is_error:
                r.read()                    # read the error's body, so .text works
            r.raise_for_status()
            for chunk in r.iter_text():
                answer += chunk
                placeholder.markdown(answer)
    except httpx.ConnectError:
        st.error("Can't reach the API. Is uvicorn running on port 8000?")
    except httpx.HTTPStatusError as exc:
        st.error(f"The API returned {exc.response.status_code}: {exc.response.text}")
    except httpx.HTTPError as exc:          # a timeout, or a dropped connection
        st.error(f"The request failed: {exc!r}")
