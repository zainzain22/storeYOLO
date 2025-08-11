# app.py

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from video import process_video

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI()

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Hanya file .mp4 yang diterima")

    # Simpan video ke folder sementara
    video_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Proses video
    try:
        output_csv = os.path.join(UPLOAD_DIR, "output_tracking_log.csv")
        process_video(video_path, output_csv)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses video: {str(e)}")

    return JSONResponse(content={"message": "✅ Berhasil memproses video", "csv_file": output_csv})
