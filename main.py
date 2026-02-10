from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
from pathlib import Path
from rag_engine import AcademicRag

app=FastAPI()
bot=AcademicRag()

@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    os.makedirs("./data", exist_ok=True)
    safe_name = Path(file.filename).name
    file_path = str(Path("data") / safe_name)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        status = bot.process_pdf(file_path)
        return {"status": status, "saved_to": file_path}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")

@app.get("/chat")
async def chat(query: str):
    response = bot.ask(query)
    return {"response": response}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
