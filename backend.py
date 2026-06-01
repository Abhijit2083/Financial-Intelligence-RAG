import numpy as np
import joblib
import faiss
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer
import requests

embeddings = np.load("../data/embeddings.npy")

chunks = joblib.load("../data/chunks.pkl")


embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

bm25 = joblib.load(
    "../data/bm25.pkl"
)


index = faiss.read_index(
    "../data/faiss_index.bin"
)


reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def vector_search(query, k=10):
    
    query_embedding = embedding_model.encode([query])
    
    distances, indices = index.search(
        np.array(query_embedding),
        k
    )
    
    results = []
    
    for idx, score in zip(indices[0], distances[0]):
        
        results.append({
            "chunk": chunks[idx],
            "vector_score": score
        })
    
    return results

def bm25_search(query, k=10):
    
    tokenized_query = query.split()
    
    scores = bm25.get_scores(tokenized_query)
    
    top_indices = np.argsort(scores)[::-1][:k]
    
    results = []
    
    for idx in top_indices:
        
        results.append({
            "chunk": chunks[idx],
            "bm25_score": scores[idx]
        })
    
    return results

def hybrid_search(query, top_k=10, companies=None):
    
    vector_results = vector_search(query, k=10)
    
    bm25_results = bm25_search(query, k=10)


    if companies:

        vector_results = [
            r for r in vector_results
            if r["chunk"]["company"].lower()
            in companies
        ]

        bm25_results = [
            r for r in bm25_results
            if r["chunk"]["company"].lower()
            in companies
        ]
    combined = {}
    
    for result in vector_results:
        
        if result["chunk"]["source_type"] != "sec_filing":
            continue
        
        chunk_text = result["chunk"]["text"]
        
        combined[chunk_text] = {
            "chunk": result["chunk"],
            "score": 1 / (
                1 + result["vector_score"]
            )
        }
    
    
    for result in bm25_results:
        
        if result["chunk"]["source_type"] != "sec_filing":
            continue
        
        chunk_text = result["chunk"]["text"]
        
        if chunk_text in combined:
            
            combined[chunk_text]["score"] += (
                result["bm25_score"]
            )
        
        else:
            
            combined[chunk_text] = {
                "chunk": result["chunk"],
                "score": result["bm25_score"]
            }
    

    ranked = sorted(
        combined.values(),
        key=lambda x: x["score"],
        reverse=True
    )
    
    return ranked[:top_k]

def compress_chunk(query, chunk_text):
    
    import re
    
    sentences = re.split(
        r'(?<=[.!?])\s+',
        chunk_text
    )
    
    ai_keywords = [
        "AI",
        "generative",
        "model",
        "LLM",
        "AWS",
        "Trainium",
        "Bedrock",
        "infrastructure",
        "machine learning",
        "foundation model",
        "Rufus"
    ]
    
    blacklist_keywords = [
        "football",
        "Prime Video",
        "satellite",
        "viewership",
        "sports"
    ]
    
    filtered_sentences = []
    
    for sentence in sentences:
        
        has_ai_keyword = any(
            keyword.lower() in sentence.lower()
            for keyword in ai_keywords
        )
        
        has_blacklist = any(
            keyword.lower() in sentence.lower()
            for keyword in blacklist_keywords
        )
        
        if has_ai_keyword and not has_blacklist:
            filtered_sentences.append(sentence)
    
    return " ".join(filtered_sentences)

def get_company_intelligence(company_name):

    results = []

    for row in temporal_results:

        if row["company"].lower() == company_name.lower():

            results.append(row)

    return results

def extract_companies(query):

    companies = [
        "amazon",
        "microsoft",
        "nvidia",
        "tesla"
    ]

    found = []

    query = query.lower()

    for company in companies:

        if company in query:
            found.append(company)

    return found

def classify_query(query):

    query = query.lower()

    intents = []

    if any(word in query for word in [
        "compare",
        "vs",
        "versus"
    ]):
        intents.append("comparison")

    if any(word in query for word in [
        "risk",
        "risks",
        "concern",
        "uncertainty"
    ]):
        intents.append("risk_analysis")

    if any(word in query for word in [
        "ai",
        "generative",
        "llm",
        "model"
    ]):
        intents.append("ai_strategy")

    if any(word in query for word in [
        "sentiment",
        "confidence",
        "optimism"
    ]):
        intents.append("sentiment_analysis")

    if not intents:
        intents.append("general_rag")

    return intents

def rerank(query, retrieved_chunks, top_k=3):
    
    pairs = [
        (
            query,
            item["chunk"]["text"]
        )
        for item in retrieved_chunks
    ]
    
    scores = reranker.predict(pairs)
    
    scored_results = []
    
    for item, score in zip(
        retrieved_chunks,
        scores
    ):
        
        scored_results.append({
            "chunk": item["chunk"],
            "score": score
        })
    
    scored_results = sorted(
        scored_results,
        key=lambda x: x["score"],
        reverse=True
    )
    
    return scored_results[:top_k]

def run_financial_system(query):
    
    print("=" * 50)
    print("USER QUERY:")
    print(query)
    
    print("=" * 50)
    
    query_intents = classify_query(query)
    
    print(f"Detected Intents: {query_intents}")
    
    print("=" * 50)
    
   
    companies = extract_companies(query)

    if "comparison" in query_intents and len(companies) >= 2:

        retrieved_chunks = []

        for company in companies:

            company_results = hybrid_search(
                f"{company} {query}",
                top_k=5,
                companies=[company]
            )

            retrieved_chunks.extend(company_results)

    else:

        retrieved_chunks = hybrid_search(
            query,
            top_k=10,
            companies=companies
        )
 
    reranked_results = rerank(
        query,
        retrieved_chunks,
        top_k=3
    )
 

    context = ""
    
    for i, result in enumerate(reranked_results):
        
        chunk = result["chunk"]
        
        compressed_text = compress_chunk(
            query,
            chunk["text"]
        )
        
        context += f"""

        DOCUMENT:
        {chunk["file_name"]}

        COMPANY:
        {chunk["company"]}

        CONTENT:
        {compressed_text}

        """
    sources_used = set()

    for result in reranked_results:

        sources_used.add(
            result["chunk"]["file_name"]
        )

    print("\nSOURCES USED:")
    print(list(sources_used))
    if "comparison" in query_intents:

        analysis_format = """

        Compare companies across:

        1. AI Infrastructure
        2. AI Products
        3. Capital Investment
        4. Risks
        5. Competitive Position

        Final Winner:
        Choose the stronger company based ONLY on retrieved evidence.

        """

    else:

        analysis_format = """

        Provide:

        1. Key Investments
        2. Key Risks
        3. Financial Implications
        4. Final Assessment

        """

    final_prompt = f"""
    
    You are an expert financial analyst AI.
    
    Answer the user's question using the retrieved financial evidence.
    When citing evidence:
    Examples:
    (Amazon statement)
    (amazon_10k_2024.pdf)

    (Microsoft statement)
    (microsoft_10k_2024.pdf)
    Never write:
    Source 1
    Source 2
    Source 3
    
    USER QUESTION:
    {query}
    
    
    RETRIEVED EVIDENCE:
    {context}
    
   
   For EVERY major claim:

    Immediately cite the supporting document.

    Example:

    Amazon is investing heavily in Trainium,
    Bedrock and SageMaker
    (amazon_10k_2024.pdf)

    Microsoft is investing in Copilot,
    advanced AI models and AI services
    (microsoft_10k_2024.pdf)

    Never make a claim without a citation.
    {analysis_format}
    
    Do not speculate about future business outcomes.

    Do not write:
    "could impact profitability"
    "could impact financial performance"
    "could reduce margins"
    unless explicitly stated in retrieved evidence.
    
    CRITICAL RULES:

    1. Use ONLY retrieved evidence.

    2. If evidence is missing, say: "Insufficient evidence."

    3. Never invent generic risks.

    4. Never mention:
    - competition
    - regulation
    - market acceptance
    - technical challenges

    unless explicitly present in the retrieved documents.

    5. If risks are not retrieved, write EXACTLY:

    "Insufficient evidence to identify specific risks."

    If evidence is insufficient:

    Write ONLY:

    "Insufficient evidence to identify specific risks."

    Stop there.

    Do not add assumptions.
    Do not add possible risks.
    Do not add hypothetical scenarios.
    Do not use:
    - could
    - may
    - might
    - potential
    - likely
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        
        json={
            "model": "mistral",
            "prompt": final_prompt,
            "stream": False
        }
    )

    ollama_result = response.json()

    if "response" not in ollama_result:
        print("OLLAMA ERROR:")

    answer = ollama_result["response"]
    print("=" * 50)
    print("FINAL ANSWER")
    print("=" * 50)
    print(answer)  
    return answer, list(sources_used), reranked_results
