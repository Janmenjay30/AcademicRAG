
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os


class AcademicRag:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Prefer the non-deprecated Ollama integration when installed.
        try:
            from langchain_ollama import OllamaLLM  # type: ignore

            self.llm = OllamaLLM(model="llama3.2")
        except Exception:
            from langchain_community.llms import Ollama

            self.llm = Ollama(model="llama3.2")
        self.vector_db = None

    def process_pdf(self, pdf_path):
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        documents = [d for d in documents if (d.page_content or "").strip()]

        if not documents:
            raise ValueError(
                "No extractable text found in this PDF (it may be scanned/images). "
                "Try an OCR'd/text-based PDF and upload again."
            )

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        chunks = [c for c in chunks if (c.page_content or "").strip()]

        if not chunks:
            raise ValueError(
                "Text splitting produced 0 chunks (PDF text may be empty). "
                "Try an OCR'd/text-based PDF."
            )

        os.makedirs("./db", exist_ok=True)
        self.vector_db = Chroma.from_documents(
            chunks,
            self.embeddings,
            persist_directory="./db",
            collection_name="academic_rag",
        )
        return "PDF processed and vector database created."
    
    def ask(self,query):
        if not self.vector_db:
            return "Please process a PDF first."

        docs = self.vector_db.similarity_search(query, k=4)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = (
            "You are a helpful academic assistant. Answer the question using ONLY the context below. "
            "If the context does not contain the answer, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        if hasattr(self.llm, "invoke"):
            return self.llm.invoke(prompt)
        return self.llm(prompt)