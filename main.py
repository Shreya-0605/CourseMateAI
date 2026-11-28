from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import JinaEmbeddings
from langchain_community.vectorstores import Chroma
load_dotenv()

embedding_model=JinaEmbeddings()

vectorstore=Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":10,
        "lambda_mult":0.5
        }
)
llm=ChatGroq(model="openai/gpt-oss-20b")
prompt=ChatPromptTemplate.from_messages(
    [("system","""
    You are a helpful assistant that summarizes text.
    Use only the provided context to answer the question.
    If you don't know the answer, just say that you don't know ."""),
     ("human", """Context:
        {context}

        Question:
        {question}
    """)
    ]
)
print("Rag system is ready to answer your questions. Type 0 to exit.")
while True:
    query=input("You: ")
    if query=="0":
        break
    docs=retriever.invoke(query) 

    context="\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt=prompt.invoke({
        "context": context,
        "question": query
    })
    response=llm.invoke(final_prompt)
    print("\n AI: ",response.content )