from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
#context window problem so we need chunking 
data=PyPDFLoader("document loaders/InternshipReport.pdf")
docs=data.load()

splitter=TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)
chunks=splitter.split_documents(docs)
print(chunks[30])
