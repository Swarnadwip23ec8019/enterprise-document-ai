import streamlit as st
import os

st.set_page_config(
    page_title="Enterprise Document AI",
    page_icon="🏢",
    layout="wide"
)

st.title("🏢 Enterprise Document Intelligence & Analytics")
st.markdown("""
Welcome to the advanced AIML platform. This application allows you to:
1. **Upload** complex business documents (PDFs).
2. **Chat** with your documents using advanced Retrieval-Augmented Generation (RAG).
3. **Analyze** automatically extracted key metrics in a Power BI-style dashboard.
""")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password")
    if api_key:
        st.session_state["api_key"] = api_key
        
    st.markdown("---")
    st.markdown("Use the navigation above to switch between pages after processing a document.")

if "api_key" not in st.session_state or not st.session_state["api_key"]:
    st.warning("⚠️ Please enter your Google Gemini API Key in the sidebar to continue.")
    st.stop()

st.header("📄 1. Upload Document")
uploaded_file = st.file_uploader("Upload a PDF Report (e.g., Annual Report, 10-K, Contract)", type="pdf")

if uploaded_file is not None:
    if st.button("Process Document", type="primary"):
        from rag_pipeline import process_pdf, create_vector_store
        from data_extractor import extract_kpis
        
        try:
            with st.spinner("1/3 Parsing PDF and extracting text..."):
                text = process_pdf(uploaded_file)
                st.session_state["document_text"] = text
                
            with st.spinner("2/3 Creating Vector Database for RAG..."):
                vectorstore = create_vector_store(text, st.session_state["api_key"])
                st.session_state["vectorstore"] = vectorstore
                
            with st.spinner("3/3 Using LLM to extract structured KPIs (this may take a minute)..."):
                kpis = extract_kpis(text, st.session_state["api_key"])
                st.session_state["kpis"] = kpis
                
            st.success("✅ Document processed successfully! You can now use the sidebar to navigate to the Chat or Dashboard pages.")
            
        except Exception as e:
            st.error(f"An error occurred during processing: {str(e)}")
