from dotenv import load_dotenv # type: ignore
load_dotenv()

import streamlit as st # type: ignore
import re

from youtube_transcript_api import YouTubeTranscriptApi # type: ignore

from langchain.text_splitter import RecursiveCharacterTextSplitter # type: ignore
from langchain_community.vectorstores import FAISS # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings # pyright: ignore[reportMissingImports]
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace # pyright: ignore[reportMissingImports]
from langchain_core.prompts import PromptTemplate # type: ignore
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda # pyright: ignore[reportMissingImports]

# --------- Extract Video ID ---------
def extract_video_id(url: str):
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", url)
    return match.group(1) if match else None

# --------- Fetch and Translate Transcript ---------
def fetch_translated_transcript(video_url: str) -> str | None:
    language_codes = [
    "af", "ak", "sq", "am", "ar", "hy", "as", "ay", "az", "bn", "eu", "be", "bho", "bs", "bg", "my", "ca",
    "ceb", "zh", "zh-HK", "zh-CN", "zh-SG", "zh-TW", "zh-Hans", "zh-Hant", "hak-TW", "nan-TW", "co", "hr",
    "cs", "da", "dv", "nl", "en", "en-US", "eo", "et", "ee", "fil", "fi", "fr", "gl", "lg", "ka", "de",
    "el", "gn", "gu", "ht", "ha", "haw", "iw", "hi", "hmn", "hu", "is", "ig", "id", "ga", "it", "ja", "jv",
    "kn", "kk", "km", "rw", "ko", "kri", "ku", "ky", "lo", "la", "lv", "ln", "lt", "lb", "mk", "mg", "ms",
    "ml", "mt", "mi", "mr", "mn", "ne", "nso", "no", "ny", "or", "om", "ps", "fa", "pl", "pt", "pa", "qu",
    "ro", "ru", "sm", "sa", "gd", "sr", "sn", "sd", "si", "sk", "sl", "so", "st", "es", "su", "sw", "sv",
    "tg", "ta", "tt", "te", "th", "ti", "ts", "tr", "tk", "uk", "ur", "ug", "uz", "vi", "cy", "fy", "xh",
    "yi", "yo"
]

    video_id = extract_video_id(video_url)
    if not video_id:
        return None

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.list(video_id)
        transcript = transcript_list.find_transcript(language_codes)
        segments = transcript.fetch()
        full_text = " ".join(
        seg.text for seg in segments
        )
        return full_text.strip() if full_text else None

    except Exception as e:
        print("Transcript fetch error:", e)
        return None

# --------- Format Retrieved Docs ---------
def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

# --------- Build Vectorstore ---------
@st.cache_resource(show_spinner=False)
def build_vectorstore(transcript_text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    documents = splitter.create_documents([transcript_text])

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store

# --------- Create Q&A Chain ---------
def create_qa_chain(vector_store):
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant answering questions only from the transcript context below.
        if the user asks to explain any term from the transcript first check if the explaination 
        is present in trasncript or not. If not present try to tell from your knowledge.If not sure just say
        i dont know.
        Return the answer in English only.

        ------------------
        Context:
        {context}
        ------------------

        Question: {question}

        If the answer is not in the context, say you don't know.
        """,
        input_variables=["context", "question"]
    )

    endpoint_llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
        task="text-generation",
        temperature=0.3,
        max_new_tokens=512
    )
    model = ChatHuggingFace(llm=endpoint_llm)

    chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    }) | prompt | model

    return chain

# --------- Streamlit UI ---------
st.set_page_config(page_title="YouTube Transcript Q&A with LLaMA", layout="centered")
st.title("YouTube Video Question Answering App")
st.caption("Using HuggingFace Inference API + Meta LLaMA 3")

# Session State
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# --------- Video URL Input ---------
with st.form("video_form"):
    video_url = st.text_input("Video Link", placeholder="Paste a valid YouTube video link here...")
    submit_url = st.form_submit_button("Fetch Transcript")

if submit_url and video_url:
    with st.spinner("Fetching transcript..."):
        transcript = fetch_translated_transcript(video_url)

    if not transcript:
        st.error("No transcript found for this video.")
    else:
        st.session_state.transcript = transcript
        st.session_state.vector_store = build_vectorstore(transcript)
        st.session_state.qa_chain = create_qa_chain(st.session_state.vector_store)
        st.success("Transcript fetched and vectorstore ready!")

# --------- Question Interface ---------
if st.session_state.qa_chain:
    with st.form("qa_form"):
        st.subheader("Ask a Question About the Video")
        user_question = st.text_input("Janie:", placeholder="Hi, my name is Janie. How can I help you?")
        submit_question = st.form_submit_button("Ask")

    if submit_question and user_question.strip():
        with st.spinner("Generating response from LLaMA..."):
            answer = st.session_state.qa_chain.invoke(user_question)
            final_answer = answer.content if hasattr(answer, "content") else answer
            st.markdown("### Answer:")
            st.write(final_answer)

    with st.expander("View Full Transcript"):
        st.text_area("Transcript", st.session_state.transcript, height=300)
