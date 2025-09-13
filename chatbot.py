#Import all the necessary libraries
import os
from google import genai
from dotenv import load_dotenv
from pypdf import PdfReader
from google.genai import types
import numpy as np

# Load environment variables and initialize Gemini client with validation
load_dotenv()

#Get the API key from the environment variables. Then initialize the Gemini client
api_key = os.getenv("GEMINI_API_KEY") 
#If the API key is not found, raise an error
if not api_key:
    raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

client = genai.Client(api_key=api_key)

#Load and process PDF file into chunks
def load_and_process_pdf(pdf_path):
    global chunks
    reader = PdfReader(pdf_path)
    #Extract the text from the PDF file
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    #Create chunks of the text
    chunks = []
    n = 5000
    overlap = 50
    for i in range(0, len(text), n - overlap):
        chunks.append(text[i:i + n])
    return chunks

#Create embeddings of the chunks
def create_embeddings(text, model="text-embedding-004", task_type="SEMANTIC_SIMILARITY"):
    global embeddings
    embeddings = client.models.embed_content(
        model=model,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return embeddings

#Calculate the cosine similarity between the query and the chunks
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

#define a function to create embeddings for all chunks
def semantic_search(query, chunks, embeddings, k=5):
    # Create embedding for the query
    query_embedding = create_embeddings([query]).embeddings[0].values
    # Calculate similarity scores list
    similarity_scores = []
    # Get the top k most similar chunks
    for i, chunk_embedding in enumerate(embeddings.embeddings):
        score = cosine_similarity(query_embedding, chunk_embedding.values)
        similarity_scores.append((i, score))
    similarity_scores.sort(key=lambda x: x[1], reverse=True)
    top_indices = [index for index, _ in similarity_scores[:k]]
    return [chunks[index] for index in top_indices]

#Generate the system prompt
system_prompt = """You can only answer questions based on the provided context. If the context does not provide enough information, please say "I don't know"."""

#define a function to generate the user prompt with context
def generate_user_prompt(query):
    context = "\n".join(semantic_search(query, chunks, embeddings))
    return f"Question: {query}\nContext: {context}"

#define a function to generate a response from the Gemini model
def generate_response(system_prompt, query, aimodel="gemini-2.5-flash"):
    # Create the user prompt with context
    user_prompt = generate_user_prompt(query)

    # Generate the response from the aimodel
    response = client.models.generate_content(
        model= aimodel,
        config=types.GenerateContentConfig(system_instruction=system_prompt),
        contents=user_prompt
    )
    return response.text

# Initialize the chatbot with the default PDF (for standalone use)
if __name__ == "__main__":
    # Load the default PDF
    pdf_path = "/Users/ivy/Desktop/K2 RAG Chatbot/ESG_Report_Klarna2020.pdf"
    chunks = load_and_process_pdf(pdf_path)
    embeddings = create_embeddings(chunks)

    print("*** Gemini chat ***")
    print("Type <q> to exit chat.")
    while True:
        prompt = input("User: ")
        if prompt == "q":
            break
        response = generate_response(system_prompt, prompt, model="gemini-2.5-flash")
        print("Gemini: " + response)
