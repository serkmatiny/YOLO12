"""
ตัวอย่างที่ 10: Production Deployment - Deploy สำหรับงานจริง

เรียนรู้:
- API server ด้วย FastAPI
- Docker containerization
- Load balancing
- Monitoring และ logging
- Error handling
"""

from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import cv2
import numpy as np
import io
import time
from typing import List, Optional
from pydantic import BaseModel
import logging
from datetime import datetime
import psutil
import os

# ตั้งค่า logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('yolo_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# สร้าง FastAPI app
app = FastAPI(
    title="YOLO12 Detection API",
    description="Production-ready YOLO12 API for object detection",
    version="1.0.0"
)

# โหลดโมเดล
try:
    model = YOLO('yolo12m.pt')
    logger.info("✅ Model loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    raise

# Model สำหรับ response
class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]

class DetectionResponse(BaseModel):
    num_detections: int
    detections: List[Detection]
    inference_time_ms: float
    image_size: tuple

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    cpu_percent: float
    memory_percent: float
    total_requests: int

# Global statistics
stats = {
    'total_requests': 0,
    'successful_requests': 0,
    'failed_requests': 0,
    'start_time': time.time()
}


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "YOLO12 Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    uptime = time.time() - stats['start_time']

    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        uptime_seconds=uptime,
        cpu_percent=psutil.cpu_percent(),
        memory_percent=psutil.virtual_memory().percent,
        total_requests=stats['total_requests']
    )


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects(
    file: UploadFile = File(...),
    conf: float = 0.5,
    iou: float = 0.7
):
    """
    Detect objects in an image

    Parameters:
    - file: Image file (jpg, png)
    - conf: Confidence threshold (0.0-1.0)
    - iou: IOU threshold for NMS (0.0-1.0)

    Returns:
    - Detection results in JSON format
    """
    stats['total_requests'] += 1
    start_time = time.time()

    try:
        # อ่านภาพ
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # ตรวจจับ
        results = model(image, conf=conf, iou=iou, verbose=False)
        inference_time = (time.time() - start_time) * 1000

        # สร้าง response
        detections = []
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for box in boxes:
                detection = Detection(
                    class_id=int(box.cls[0]),
                    class_name=model.names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    bbox=box.xyxy[0].tolist()
                )
                detections.append(detection)

        stats['successful_requests'] += 1

        logger.info(f"✅ Detection successful: {len(detections)} objects, "
                   f"{inference_time:.2f}ms")

        return DetectionResponse(
            num_detections=len(detections),
            detections=detections,
            inference_time_ms=inference_time,
            image_size=(image.shape[1], image.shape[0])
        )

    except Exception as e:
        stats['failed_requests'] += 1
        logger.error(f"❌ Detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/visualize", tags=["Detection"])
async def detect_and_visualize(
    file: UploadFile = File(...),
    conf: float = 0.5,
    iou: float = 0.7
):
    """
    Detect objects and return annotated image

    Parameters:
    - file: Image file (jpg, png)
    - conf: Confidence threshold
    - iou: IOU threshold

    Returns:
    - Annotated image with bounding boxes
    """
    try:
        # อ่านภาพ
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # ตรวจจับ
        results = model(image, conf=conf, iou=iou, verbose=False)

        # วาดผลลัพธ์
        annotated = results[0].plot()

        # แปลงเป็น bytes
        _, buffer = cv2.imencode('.jpg', annotated)
        io_buf = io.BytesIO(buffer)

        return StreamingResponse(io_buf, media_type="image/jpeg")

    except Exception as e:
        logger.error(f"❌ Visualization failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["General"])
async def get_statistics():
    """Get API statistics"""
    uptime = time.time() - stats['start_time']

    return {
        "uptime_seconds": uptime,
        "uptime_readable": str(datetime.timedelta(seconds=int(uptime))),
        "total_requests": stats['total_requests'],
        "successful_requests": stats['successful_requests'],
        "failed_requests": stats['failed_requests'],
        "success_rate": (stats['successful_requests'] / stats['total_requests'] * 100
                        if stats['total_requests'] > 0 else 0),
        "avg_requests_per_second": stats['total_requests'] / uptime if uptime > 0 else 0
    }


@app.post("/batch-detect", tags=["Detection"])
async def batch_detect(
    files: List[UploadFile] = File(...),
    conf: float = 0.5,
    iou: float = 0.7
):
    """
    Detect objects in multiple images

    Parameters:
    - files: List of image files
    - conf: Confidence threshold
    - iou: IOU threshold

    Returns:
    - Detection results for all images
    """
    results_list = []

    for i, file in enumerate(files):
        try:
            # อ่านภาพ
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                results_list.append({
                    "filename": file.filename,
                    "error": "Invalid image file"
                })
                continue

            # ตรวจจับ
            results = model(image, conf=conf, iou=iou, verbose=False)

            # สร้าง response
            detections = []
            if len(results[0].boxes) > 0:
                boxes = results[0].boxes
                for box in boxes:
                    detection = {
                        "class_id": int(box.cls[0]),
                        "class_name": model.names[int(box.cls[0])],
                        "confidence": float(box.conf[0]),
                        "bbox": box.xyxy[0].tolist()
                    }
                    detections.append(detection)

            results_list.append({
                "filename": file.filename,
                "num_detections": len(detections),
                "detections": detections
            })

        except Exception as e:
            results_list.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {"results": results_list}


# เริ่ม server
if __name__ == "__main__":
    import uvicorn

    print("🚀 Starting YOLO12 API Server...")
    print("📖 Docs: http://localhost:8000/docs")
    print("🏥 Health: http://localhost:8000/health")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        workers=1,  # เพิ่ม workers สำหรับ production
        log_level="info"
    )
