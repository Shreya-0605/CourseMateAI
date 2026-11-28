from langchain_community.document_loaders import WebBaseLoader

url="https://help.pinterest.com/en/guide/all-about-pinterest"
data=WebBaseLoader(url)
docs=data.load()
print(docs[0].page_content)