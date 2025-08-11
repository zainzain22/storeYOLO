# app.py
import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from video import process_video_with_heatmap

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Video Heatmap API", version="1.0.0", description="API untuk upload dan memproses video menjadi heatmap.")

# =========================
# Model untuk response
# =========================
class SuccessResponse(BaseModel):
    message: str
    csv_file: str
    image_file: str

class ErrorResponse(BaseModel):
    detail: str

# =========================
# Endpoint Upload
# =========================
@app.post(
    "/upload-video",
    response_model=SuccessResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Format file tidak valid"},
        500: {"model": ErrorResponse, "description": "Kesalahan saat memproses video"},
    },
    summary="Upload dan proses video",
    description="Endpoint ini menerima file `.mp4`, memprosesnya, lalu menghasilkan file CSV dan Heatmap PNG."
)
async def upload_video(file: UploadFile = File(...)):
    # Cek format file
    if not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Hanya file .mp4 yang diterima")

    # Simpan video
    video_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Proses video
    try:
        output_csv = os.path.join(UPLOAD_DIR, "output_tracking_log.csv")
        output_img = os.path.join(UPLOAD_DIR, "output_heatmap.png")

        process_video_with_heatmap(video_path, output_csv, output_img)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses video: {str(e)}")

    return SuccessResponse(
        message="Berhasil memproses video",
        csv_file=output_csv,
        image_file=output_img
    )
