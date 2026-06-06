import os
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

def process_pdf(uploaded_file):
    """Extracts text from an uploaded PDF file."""
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

def create_vector_store(text, api_key):
    """Creates a Chroma vector store from the provided text."""
    os.environ["GOOGLE_API_KEY"] = api_key
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_text(text)
    documents = [Document(page_content=chunk) for chunk in chunks]
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    vectorstore = Chroma.from_documents(documents=documents, embedding=embeddings)
    return vectorstore

def setup_rag_chain(vectorstore, api_key):
    """Sets up the Retrieval-Augmented Generation (RAG) chain."""
    os.environ["GOOGLE_API_KEY"] = api_key
    
    # We use gemini-1.5-pro for complex reasoning tasks
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    system_prompt = (
        "You are an expert business and data analyst. "
        "Use the following pieces of retrieved context to answer the user's question. "
        "If the answer is not contained within the context, state clearly that you do not know. "
        "Do not hallucinate external information. Always provide professional and detailed answers.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain
