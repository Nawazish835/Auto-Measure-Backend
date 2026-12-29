from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from measure_engine import measure_person_height, measure_object_dimensions

app = FastAPI(title="AutoMeasure API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://auto-measure-frontend.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "AutoMeasure API running"}


@app.post("/measure/person")
async def api_measure_person(
    file: UploadFile = File(...),
    ref_type: str = Form("card"),
):
    image_bytes = await file.read()
    try:
        return measure_person_height(image_bytes, ref_type=ref_type)
    except Exception as e:
        return {"error": str(e)}


@app.post("/measure/object")
async def api_measure_object(
    file: UploadFile = File(...),
    ref_type: str = Form("card"),
):
    image_bytes = await file.read()
    try:
        return measure_object_dimensions(image_bytes, ref_type=ref_type)
    except Exception as e:
        return {"error": str(e)}
