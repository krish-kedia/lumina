import logging
import os
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from src.chains.config import QA_MODEL_NAME, REFORMATTER_MODEL_NAME
from langchain_fireworks import ChatFireworks
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from src.retriever.load_vectors import load_single_document_vector_db


class DocumentQAChain:
    """
    Lumina's core Q&A chain for a single document.
    Supports multi-turn conversation via history-aware retrieval.
    """

    def __init__(self, retriever, doc_name: str):
        try:
            # Primary chat model
            self.chat_model = ChatFireworks(model=QA_MODEL_NAME, temperature=0.1)

            # Reformatter model — instantiated once, reused on every call
            self.reformatter = ChatFireworks(
                model=REFORMATTER_MODEL_NAME,
                temperature=0.2,
            )

            # --- History-aware retrieval chain for focused document chat ---
            self.history: list = []

            doc_base = os.path.splitext(doc_name)[0]
            # Strip leading path components (e.g., "data/") if present
            doc_base = os.path.basename(doc_base)

            single_vector_db, _ = load_single_document_vector_db(doc_base, "single_docs")
            single_retriever = single_vector_db.as_retriever(
                search_type="mmr", search_kwargs={"k": 6, "fetch_k": 20}
            )

            # Prompt to reformulate follow-up questions using chat history
            contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Given a chat history and the latest user question which might reference "
                        "context in the chat history, formulate a standalone question that can be "
                        "understood without the chat history. Do NOT answer the question — just "
                        "reformulate it if needed and otherwise return it as is.",
                    ),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )

            self.history_aware_retriever = create_history_aware_retriever(
                self.chat_model, single_retriever, contextualize_q_prompt
            )

            # Final Q&A prompt with retrieved context
            qa_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are Lumina, an intelligent document assistant. Use the following "
                        "retrieved context to answer the question. If you don't know the answer, "
                        "say so honestly. Keep your answer concise and factual.\n\n{context}",
                    ),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )

            question_answer_chain = create_stuff_documents_chain(self.chat_model, qa_prompt)
            self.rag_chain = create_retrieval_chain(
                self.history_aware_retriever, question_answer_chain
            )

            logging.info(f"DocumentQAChain initialized for document: '{doc_name}'")

        except Exception as e:
            logging.error(f"Error initializing DocumentQAChain: {e}")
            raise

    def invoke_chain(self, query: str) -> str:
        """
        Run the RAG chain for a user query, maintaining conversation history.
        Appends both the human message and AI response to history for proper
        multi-turn context awareness.
        """
        try:
            response = self.rag_chain.invoke({"input": query, "chat_history": self.history})
            raw_answer = response.get("answer", "")

            # Use the reformatter to produce a clean, concise final answer
            reformat_system = SystemMessage(
                content=(
                    "You are a precise answer formatter. Given a user query and a raw answer, "
                    "produce only the final, clean, concise answer. No preamble, no 'AI:', "
                    "no 'Assistant:', just the direct answer."
                )
            )
            reformat_human = HumanMessage(
                content=f"Query: {query}\nRaw answer: {raw_answer}"
            )
            final_answer = self.reformatter.invoke(
                [reformat_system, reformat_human]
            ).content

            # Store both sides of the conversation in history
            self.history.append(HumanMessage(content=query))
            self.history.append(AIMessage(content=final_answer))

            return final_answer

        except Exception as e:
            logging.error(f"Error in DocumentQAChain.invoke_chain: {e}")
            raise
