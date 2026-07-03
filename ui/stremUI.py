import streamlit as st
import requests

# -----------------------------
# PAGE TITLE
# -----------------------------

st.title("PDF RAG Chatbot")

# -----------------------------
# SESSION MEMORY
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# DISPLAY OLD MESSAGES
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

# -----------------------------
# USER INPUT
# -----------------------------

prompt = st.chat_input(
    "Ask a question"
)

if prompt:

    # -----------------------------
    # SHOW USER MESSAGE
    # -----------------------------

    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # -----------------------------
    # API CALL
    # -----------------------------

    response = requests.post(
        "http://127.0.0.1:8000/chat",
        json={
            "question": prompt,
            "history":
                st.session_state.messages
        }
    )

    answer = response.json()["answer"]

    # -----------------------------
    # SHOW ASSISTANT RESPONSE
    # -----------------------------

    with st.chat_message(
        "assistant"
    ):

        placeholder = st.empty()

        typed_text = ""

        for char in answer:

            typed_text += char

            placeholder.markdown(
                typed_text
            )

    # -----------------------------
    # SAVE ASSISTANT MESSAGE
    # -----------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )