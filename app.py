#import necessary libraries
import streamlit as st
import chatbot # Import the chatbot module containing the core logic

# --- Streamlit UI ---
# Title of the app
st.title("Klarna ESG Expert")
st.write("Ask a question about Klarna's 2020 ESG report and strategy. Type <q> to exit chat.")

# Set the path to the PDF file
pdf_path = "ESG_Report_Klarna2020.pdf"

# Load data and create embeddings. This will run only once due to Streamlit's caching.
# We wrap the core functions in Streamlit's cache decorator here.
@st.cache_resource
def get_cached_data():
    """Caches the expensive data loading and embedding process."""
    try:
        chunks = chatbot.load_and_process_pdf(pdf_path)
        embeddings = chatbot.create_embeddings(chunks)
        return chunks, embeddings
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

# Load and process the PDF, and create embeddings
with st.spinner("Processing PDF and creating embeddings..."):
    chunks, embeddings = get_cached_data()

st.success("PDF loaded and ready!")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate the system prompt
    system_prompt = "You can only answer questions based on the provided context. If the context does not provide enough information, please say 'I don't know'."

    # Get a response from the model by calling the imported function
    try:
        chunks = chatbot.load_and_process_pdf(pdf_path)
        embeddings = chatbot.create_embeddings(chunks)
        response_text = chatbot.generate_response(
            system_prompt, 
            prompt, 
        )
    except Exception as e:
        response_text = "An error occurred while generating the response. Please try again."
        st.error(f"Error: {e}")

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    
    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(response_text)
