"""Build a RAG chain for the supplied retriever settings and system prompt."""

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

from .prompts import DOCUMENT_TEMPLATE


def build_chain(llm, store, system_prompt, *, search_type, search_kwargs):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])
    documents_chain = create_stuff_documents_chain(
        llm, prompt, document_prompt=PromptTemplate.from_template(DOCUMENT_TEMPLATE)
    )
    retriever = store.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
    chain = create_retrieval_chain(retriever=retriever, combine_docs_chain=documents_chain)
    return chain
