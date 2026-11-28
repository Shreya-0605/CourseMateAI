from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import JinaEmbeddings
from dotenv import load_dotenv

load_dotenv()
#custom docs
from langchain_core.documents import Document
docs=[Document(page_content="This is a test document for vector store.", metadata={"source":"test document"}),
      Document(page_content="This is another test document for vector store.", metadata={"source":"test document 2"}),
      Document(page_content="This is a third test document for vector store.", metadata={"source":"test document 3"})]

embedding_model=JinaEmbeddings()

vectorstore=Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

result=vectorstore.similarity_search("what is third document about?",k=2)
for i in result:
    print(i.page_content)
    print(i.metadata)

retriver=vectorstore.as_retriever()
docs=retriver.invoke("what is second document about?")
print(docs[0].page_content)