from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import TokenTextSplitter

data=TextLoader("document loaders/notes.txt")
#character text splitting
splitter=CharacterTextSplitter(
    separator= "",
    chunk_size=100,
    chunk_overlap=1
)

docs=data.load()
chunks=splitter.split_documents(docs)
for i in chunks:
    print(i.page_content)
    print()
    print()

splitter1=TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)
chunks=splitter1.split_documents(docs)
print(chunks[30])
