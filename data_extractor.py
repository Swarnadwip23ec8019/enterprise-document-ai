import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

def extract_kpis(text, api_key):
    """Uses Gemini 1.5 Pro to extract structured JSON data from the document text."""
    os.environ["GOOGLE_API_KEY"] = api_key
    
    # We use gemini-1.5-pro for its long context window and complex reasoning
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
    
    system_prompt = (
        "You are an expert data analyst. Read the following document and extract key performance indicators (KPIs) "
        "and business metrics into a valid JSON format. "
        "The JSON should contain a single key 'metrics' which is a list of objects. "
        "Each object should have: "
        "'category' (e.g., Financial, Operational, Risk, General), "
        "'metric_name' (e.g., Total Revenue, Net Income, Active Users), "
        "'value' (the numerical or textual value), "
        "'unit' (e.g., USD, Percentage, Count). "
        "If the document doesn't contain numerical metrics, extract important categorical entities (like 'Main Competitors', 'Key Risks'). "
        "Ensure the response is ONLY a raw valid JSON object. Do not wrap it in markdown block quotes."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Here is the document text:\n\n{text}"),
    ])
    
    chain = prompt | llm
    
    # Limit to 500k characters to avoid extreme costs/latency while still capturing most documents
    safe_text = text[:500000]
    
    try:
        response = chain.invoke({"text": safe_text})
        output_content = response.content.strip()
        
        # Clean up any potential markdown wrapper the LLM might still add
        if output_content.startswith("```json"):
            output_content = output_content[7:]
        if output_content.startswith("```"):
            output_content = output_content[3:]
        if output_content.endswith("```"):
            output_content = output_content[:-3]
            
        data = json.loads(output_content.strip())
        return data
    except Exception as e:
        print(f"Error during extraction: {e}")
        return {"metrics": [{"category": "Error", "metric_name": "Extraction Failed", "value": str(e), "unit": "N/A"}]}
