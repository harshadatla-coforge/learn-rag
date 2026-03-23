import json
import os
import atexit

from chainlit import Message, on_chat_start
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import chainlit as cl


def cleanup():
    """Clean up chat history by removing the file."""
    if os.path.exists('chat_history.json'):
        os.remove('chat_history.json')


def retrieve_context_from_chroma(query: str, chroma_dir: str = "./chroma_db", k: int = 3) -> str:
    """
    Retrieve relevant documents from Chroma DB based on the query.
    
    Args:
        query (str): The user's query to search for relevant documents
        chroma_dir (str): Path to the Chroma DB directory
        k (int): Number of documents to retrieve
    
    Returns:
        str: Formatted context from retrieved documents
    """
    try:
        # Initialize embeddings
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        
        # Load the Chroma vector store
        vector_store = Chroma(
            persist_directory=chroma_dir,
            embedding_function=embeddings,
            collection_name="documents"
        )
        
        # Retrieve relevant documents
        retrieved_docs = vector_store.similarity_search(query, k=k)
        
        if not retrieved_docs:
            return ""
        
        # Format the context from retrieved documents
        context = "\n\n".join([f"[Source {i+1}]\n{doc.page_content}" 
                              for i, doc in enumerate(retrieved_docs)])
        return context
    
    except Exception as e:
        print(f"Warning: Could not retrieve context from Chroma DB: {e}")
        return ""


# Register cleanup to run on program exit
atexit.register(cleanup)

@on_chat_start
async def main():
    await Message(
        content=f"Hello, How can I help you today?",
    ).send()


@cl.on_message
async def run_chatbot(message: cl.Message):
    """
    A chatbot that uses LangChain with Ollama to interact with gemma:3,
    retrieves context from Chroma DB (RAG), and maintains conversation history.
    """
    model_name = "gemma3"
    chat = ChatOllama(model=model_name)
    
    # Get or initialize the messages list from the user session
    messages = cl.user_session.get("messages", [
        SystemMessage(content='You are a helpful and concise assistant. Use the provided context to answer questions accurately.')
    ])

    user_input = str(message.content)

    # Retrieve context from Chroma DB
    context = retrieve_context_from_chroma(user_input, k=3)
    
    # Create enhanced system message with RAG context
    system_content = 'You are a helpful and concise assistant. Use the provided context to answer questions accurately.'
    if context:
        system_content += f"\n\nRelevant context from documents:\n{context}"
    
    # Update the system message with context
    enhanced_messages = [SystemMessage(content=system_content)]
    # Add conversation history (skip the original system message)
    enhanced_messages.extend(messages[1:] if len(messages) > 0 and isinstance(messages[0], SystemMessage) else messages)
    
    # Add the user's message to the history
    enhanced_messages.append(HumanMessage(content=user_input))

    try:
        # Send the entire conversation history with context to the model
        response = chat.invoke(enhanced_messages)

        # Get the model's response
        assistant_response = response.content

        # Get token counts
        input_tokens = response.response_metadata.get('prompt_eval_count', 'N/A')
        output_tokens = response.response_metadata.get('eval_count', 'N/A')

        # Send the response back to the user
        await cl.Message(content=f"{assistant_response}"
                                 # f"\n\n*Input tokens: {input_tokens}*\n*Output tokens: {output_tokens}*"
                                 f"").send()

        # Add the assistant's response to the history
        messages.append(HumanMessage(content=user_input))
        messages.append(AIMessage(content=assistant_response))

        # Update the session
        cl.user_session.set("messages", messages)

        # Save the updated messages to chat_history.json
        with open('chat_history.json', 'w') as f:
            json.dump([msg.model_dump() for msg in messages], f)

    except Exception as e:
        await cl.Message(content=f"An error occurred: {e}").send()



if __name__ == "__main__":
    cl.run()
