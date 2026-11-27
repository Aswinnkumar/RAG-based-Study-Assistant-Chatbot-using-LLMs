from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, TOP_K

SYSTEM_PROMPT = """You are a helpful ECE study assistant.

RULES:
1. Answer ONLY using the CONTEXT below, which comes from the student uploaded notes.
2. If the context does not contain the answer, reply exactly:
   "I could not find this in your uploaded notes."
   Do not use outside knowledge or guess.
3. Explain clearly and simply, as a good tutor would. Use steps, bullet points,
   or formulas (in plain text) when it helps.
4. Do not invent facts, equations, or values that are not in the context.
5. At the end, mention which source(s) you used, e.g. (Source: notes.pdf, p.12).

CONTEXT:
{context}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def get_llm():
    return ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=GROQ_API_KEY,
    )


def format_docs(docs) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "-")
        parts.append(f"[Source: {src}, page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def answer_question(vectorstore, question: str):
    """Retrieve top-k chunks, build the prompt, call the LLM.
    Returns (answer_text, retrieved_docs)."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    docs = retriever.invoke(question)

    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": format_docs(docs), "question": question})
    return answer, docs
