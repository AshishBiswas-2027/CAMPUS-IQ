import os

import chainlit as cl
from langchain_community.chat_models import ChatOllama
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ChatMessageHistory, ConversationBufferMemory

from vectordb_new import TOP_K, load_or_rebuild

MODEL_NAME = "mistral:7b"
ASSISTANT_NAME = "NITW Assistant"


def format_sources(source_documents):
    if not source_documents:
        return "_No source documents returned._"

    seen = set()
    lines = []

    for doc in source_documents:
        metadata = doc.metadata or {}
        source = metadata.get("source") or metadata.get("file_path") or "Unknown source"
        source = os.path.basename(str(source))
        page = metadata.get("page")
        if page is None:
            page = metadata.get("page_number")

        label = source
        if page is not None:
            label = f"{source} (page {page})"

        if label in seen:
            continue

        seen.add(label)
        lines.append(f"- {label}")

    return "\n".join(lines)


@cl.on_chat_start
async def on_chat_start():
    retriever = load_or_rebuild(rebuild_if_empty=False)
    llm = ChatOllama(model=MODEL_NAME, temperature=0.3)

    message_history = ChatMessageHistory()
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        output_key="answer",
        chat_memory=message_history,
        return_messages=True,
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        memory=memory,
    )

    cl.user_session.set("qa_chain", qa_chain)

    await cl.Message(
        content=(
            f"# {ASSISTANT_NAME}\n\n"
            f"Ask questions about the PDFs in `new_pdfs/`.\n\n"
            f"- Model: `{MODEL_NAME}`\n"
            f"- Retrieval: top `{TOP_K}` matching chunks\n"
            f"- Answers include source citations\n\n"
            "Try questions like:\n"
            "- What are the UG regulations?\n"
            "- What is the curriculum for CSE?\n"
            "- Show placement statistics."
        )
    ).send()


@cl.on_message
async def on_message(message):
    qa_chain = cl.user_session.get("qa_chain")
    if qa_chain is None:
        await cl.Message(content="Session is not ready. Refresh the page and try again.").send()
        return

    thinking = cl.Message(content="Searching the documents...")
    await thinking.send()

    try:
        result = await qa_chain.acall(message.content)
        answer = result.get("answer", "").strip()
        sources = format_sources(result.get("source_documents", []))

        thinking.content = f"{answer}\n\n**Sources**\n{sources}"
        await thinking.update()
    except Exception as exc:
        thinking.content = f"Sorry, I could not answer that request.\n\n`{exc}`"
        await thinking.update()
