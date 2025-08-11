from rag_chain import RAGChainBuilder
from flipkart.config import Config

# Example loop to invoke the RAG chain
def invoke_rag_chain():
    # Initialize the vector store (replace with actual implementation)
    vector_store = None  # Replace with your vector store instance

    # Create an instance of RAGChainBuilder
    rag_chain_builder = RAGChainBuilder(vector_store)

    # Build the RAG chain
    rag_chain = rag_chain_builder.build_chain()

    # Example input data for the loop
    user_inputs = [
        "What are the reviews for the iPhone 14 Pro?",
        "How is the battery life?",
        "What about the camera?"
    ]

    session_id = "example_session"

    for user_input in user_inputs:
        # Prepare the input payload
        input_payload = {
            "input": user_input,
            "chat_history": rag_chain_builder._get_history(session_id)
        }

        # Invoke the RAG chain
        output = rag_chain.invoke(input_payload)

        # Print the output
        print(f"User Input: {user_input}")
        print(f"Bot Response: {output['answer']}")

if __name__ == "__main__":
    invoke_rag_chain()
