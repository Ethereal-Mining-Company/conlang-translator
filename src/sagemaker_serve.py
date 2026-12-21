import uvicorn
from fastapi import FastAPI
from app import TranslateRequest, translate_text

sm_app = FastAPI()

@sm_app.get("/ping")
def ping():
    return {"status": "ok"}

@sm_app.post("/invocations")
def invocations(req: TranslateRequest):
    return translate_text(req)

if __name__ == "__main__":
    uvicorn.run(sm_app, host="0.0.0.0", port=8080)
