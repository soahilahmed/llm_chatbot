
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. API key load karo
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# 2. Streamlit page
st.set_page_config(
    page_title="My RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 My RAG Chatbot")
st.caption("Chat with your PDF using Groq")

# 3. Session state initialize karo
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None

if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None

# 4. PDF upload
with st.sidebar:
    st.header("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Apni PDF select karo",
        type=["pdf"]
    )

    if st.button("Process PDF", use_container_width=True):

        if uploaded_file is None:
            st.warning("Pehle PDF upload karo.")

        else:
            try:
                # PDF se text extract karo
                reader = PdfReader(uploaded_file)

                full_text = ""

                for page in reader.pages:
                    full_text += (page.extract_text() or "") + "\n"

                if not full_text.strip():
                    st.error(
                        "PDF se text nahi mila. "
                        "Scanned PDF ke liye OCR chahiye ho sakta hai."
                    )

                else:
                    # Text ko chhote chunks mein divide karo
                    words = full_text.split()
                    chunk_size = 150
                    overlap = 30

                    chunks = []

                    for i in range(
                        0, len(words), chunk_size - overlap
                    ):
                        chunk = " ".join(
                            words[i:i + chunk_size]
                        )

                        if chunk.strip():
                            chunks.append(chunk)

                    # TF-IDF se text vectors banao
                    vectorizer = TfidfVectorizer(
                        stop_words="english"
                    )

                    tfidf_matrix = vectorizer.fit_transform(
                        chunks
                    )

                    # Results session mein save karo
                    st.session_state.chunks = chunks
                    st.session_state.vectorizer = vectorizer
                    st.session_state.tfidf_matrix = tfidf_matrix

                    # Purani conversation clear karo
                    st.session_state.messages = []

                    st.success(
                        f"PDF ready! {len(chunks)} chunks ban gaye."
                    )

            except Exception as e:
                st.error(f"PDF process nahi hui: {e}")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear PDF Data", use_container_width=True):
        st.session_state.chunks = []
        st.session_state.vectorizer = None
        st.session_state.tfidf_matrix = None
        st.session_state.messages = []
        st.rerun()

# 5. Chat history display karo
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. User ka question
question = st.chat_input("PDF ke baare mein question poochho...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if not api_key:
            st.error("GROQ_API_KEY .env file mein nahi mili.")

        elif not st.session_state.chunks:
            st.warning("Pehle sidebar se PDF upload aur process karo.")

        else:
            try:
                with st.spinner("Relevant information search ho rahi hai..."):

                    # 7. Question ko vector mein convert karo
                    vectorizer = st.session_state.vectorizer

                    question_vector = vectorizer.transform(
                        [question]
                    )

                    # 8. Har chunk ki similarity calculate karo
                    similarities = cosine_similarity(
                        question_vector,
                        st.session_state.tfidf_matrix
                    ).flatten()

                    # Top 3 relevant chunks select karo
                    # top_indices = similarities.argsort()[-3:][::-1]

                    # relevant_chunks = [
                    #     st.session_state.chunks[i]
                    #     for i in top_indices
                    #     if similarities[i] > 0
                    # ]
                    
                    # # Step 1: Top 3 similar chunks ke indexes nikalo
                    # top_indices = similarities.argsort()[-3:][::-1]

                    # # Step 2: Similarity threshold set karo
                    # threshold = 0.20

                    # # Step 3: Sirf threshold pass karne wale chunks lo
                    # relevant_chunks = [
                    #     st.session_state.chunks[i]
                    #     for i in top_indices
                    #     if similarities[i] >= threshold
                    # ]
                    
                    # Top 3 chunks find karo
                    top_indices = similarities.argsort()[-3:][::-1]

                    # Threshold set karo
                    threshold = 0.20

                    # Debugging: retrieved chunks aur scores dekho
                    with st.expander("RAG Debugging: Similarity Scores"):
                        for i in top_indices:
                            st.write(f"Similarity Score: {similarities[i]:.3f}")
                            st.write(st.session_state.chunks[i])
                            st.divider()

                    # Sirf relevant chunks select karo
                    relevant_chunks = [
                        st.session_state.chunks[i]
                        for i in top_indices
                        if similarities[i] >= threshold
                    ]


                    # Step 4: Check karo relevant chunks mile ya nahi
                    if not relevant_chunks:
                        answer = (
                            "Sorry, uploaded PDF mein is sawal ka "
                            "relevant jawab nahi mila."
                        )
                        st.warning(answer)

                    else:
                        # Relevant chunks ko ek context mein combine karo
                        context = "\n\n".join(relevant_chunks)

                        # Ab is context ko Groq API ko bhejna hai
                        # Apna existing Groq response wala code yahan rakho


                    if not relevant_chunks:
                        st.warning(
                            "PDF mein question se matching text nahi mila."
                        )

                    else:
                        context = "\n\n".join(relevant_chunks)

                        # 9. Retrieved context Groq ko bhejo
                        client = Groq(api_key=api_key)

                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "Answer the user using the provided "
                                    "PDF context. If the answer is not "
                                    "in the context, say that the PDF "
                                    "does not provide enough information. "
                                    "Do not invent facts. Reply in the "
                                    "same language as the user.\n\n"
                                    "PDF CONTEXT:\n" + context
                                )
                            }
                        ]

                        # Recent conversation context
                        for msg in st.session_state.messages[-7:]:
                            messages.append(msg)

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-20b",
                            messages=messages,
                            temperature=0.2
                        )

                        answer = response.choices[0].message.content

                        st.markdown(answer)

                        with st.expander("Retrieved text dekho"):
                            for i, chunk in enumerate(
                                relevant_chunks, start=1
                            ):
                                st.markdown(f"**Chunk {i}:**")
                                st.write(chunk)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

            except Exception as e:
                st.error(f"Error: {e}")
