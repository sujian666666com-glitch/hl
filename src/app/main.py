"""FastAPI application and WebSocket server."""

import asyncio
import time
import tempfile
import json
import csv
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from werkzeug.utils import secure_filename

from app.schemas import (
    HealthResponse,
    ReportRequest,
    ReportResponse,
    SessionCreate,
    SessionResponse,
    WebSocketMessage,
    VideoUploadResponse,
    VideoProcessingStatus,
    VideoDetectionResults,
    VideoExportRequest,
    VideoExportResponse,
    FrameDetectionResult,
)
from app.video_processor import video_processor
from analytics.exporter import ReportExporter
from analytics.stats import StatisticsAggregator
from config import get_config
from logging_config import get_logger

logger = get_logger(__name__)

# Version
__version__ = "0.1.0"

# Global state
app_start_time: float = 0
active_sessions: Dict[str, "SessionManager"] = {}


class SessionManager:
    """Manages a single recognition session."""

    def __init__(self, session_id: str, source: str = "camera", source_path: Optional[str] = None):
        self.session_id = session_id
        self.source = source
        self.source_path = source_path
        self.stats = StatisticsAggregator()
        self.websocket_clients: list = []
        self.is_running = False
        self.start_time = time.time()

    async def add_client(self, websocket: WebSocket):
        """Add WebSocket client."""
        await websocket.accept()
        self.websocket_clients.append(websocket)
        logger.info(f"Client connected to session {self.session_id}")

    def remove_client(self, websocket: WebSocket):
        """Remove WebSocket client."""
        if websocket in self.websocket_clients:
            self.websocket_clients.remove(websocket)
        logger.info(f"Client disconnected from session {self.session_id}")

    async def broadcast(self, message: WebSocketMessage):
        """Broadcast message to all clients."""
        for client in self.websocket_clients:
            try:
                await client.send_json(message.model_dump())
            except Exception as e:
                logger.error(f"Failed to send message: {e}")

    async def run(self):
        """Run the session processing loop."""
        self.is_running = True
        self.stats.start_session(self.start_time)
        logger.info(f"Session {self.session_id} started")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global app_start_time
    app_start_time = time.time()
    logger.info(f"Starting Pose Action MVP v{__version__}")

    yield

    # Cleanup
    logger.info("Shutting down...")
    for session in active_sessions.values():
        session.is_running = False
    active_sessions.clear()


def create_app() -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="Pose Action MVP",
        description="Real-time human pose estimation and action recognition API",
        version=__version__,
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    register_routes(app)

    return app


def register_routes(app: FastAPI):
    """Register API routes."""

    @app.get("/", response_class=FileResponse)
    async def root():
        """Root endpoint - serve API info."""
        return {
            "name": "Pose Action MVP",
            "version": __version__,
            "docs": "/docs",
        }

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        import torch
        return HealthResponse(
            status="ok",
            version=__version__,
            uptime_seconds=time.time() - app_start_time,
            active_sessions=len(active_sessions),
            gpu_available=torch.cuda.is_available() if hasattr(torch, "cuda") else False,
        )

    @app.post("/sessions", response_model=SessionResponse)
    async def create_session(request: SessionCreate):
        """Create a new recognition session."""
        import uuid
        session_id = f"session_{uuid.uuid4().hex[:8]}"

        session = SessionManager(
            session_id=session_id,
            source=request.source,
            source_path=request.source_path,
        )
        active_sessions[session_id] = session

        logger.info(f"Created session {session_id}")
        return SessionResponse(
            session_id=session_id,
            status="created",
            message="Session created successfully",
        )

    @app.get("/sessions/{session_id}")
    async def get_session(session_id: str):
        """Get session info."""
        if session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")

        session = active_sessions[session_id]
        return {
            "session_id": session_id,
            "source": session.source,
            "is_running": session.is_running,
            "start_time": session.start_time,
            "clients": len(session.websocket_clients),
        }

    @app.delete("/sessions/{session_id}")
    async def stop_session(session_id: str):
        """Stop and remove a session."""
        if session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")

        session = active_sessions[session_id]
        session.is_running = False
        session.stats.end_session()

        del active_sessions[session_id]
        logger.info(f"Stopped session {session_id}")

        return {"message": f"Session {session_id} stopped"}

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(websocket: WebSocket, session_id: str):
        """WebSocket endpoint for real-time streaming."""
        if session_id not in active_sessions:
            await websocket.close(code=4004, reason="Session not found")
            return

        session = active_sessions[session_id]
        await session.add_client(websocket)

        try:
            while session.is_running:
                # Keep connection alive and handle incoming messages
                data = await asyncio.wait_for(websocket.receive_json(), timeout=30.0)

                # Process incoming commands
                if data.get("type") == "ping":
                    await websocket.send_json({"type": "pong", "timestamp": time.time()})

        except WebSocketDisconnect:
            session.remove_client(websocket)
        except asyncio.TimeoutError:
            # Send keepalive
            await websocket.send_json({"type": "ping", "timestamp": time.time()})
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            session.remove_client(websocket)

    @app.post("/reports", response_model=ReportResponse)
    async def export_report(request: ReportRequest):
        """Export session report."""
        if request.session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")

        session = active_sessions[request.session_id]
        exporter = ReportExporter()

        paths = exporter.export_all(session.stats, formats=[request.format])

        if request.format not in paths:
            raise HTTPException(status_code=500, detail="Export failed")

        filepath = paths[request.format]
        file_size = filepath.stat().st_size

        return ReportResponse(
            download_url=f"/downloads/{filepath.name}",
            format=request.format,
            size_bytes=file_size,
        )

    @app.get("/downloads/{filename}")
    async def download_report(filename: str):
        """Download exported report."""
        config = get_config()
        filepath = config.analytics.export_dir / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="File not found")

        return FileResponse(
            filepath,
            filename=filename,
            media_type="application/octet-stream",
        )

    # === Video Upload Endpoints ===

    @app.post("/videos/upload", response_model=VideoUploadResponse)
    async def upload_video(file: UploadFile = File(...)):
        """Upload a video file for pose detection processing."""
        # Validate filename
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        filename = secure_filename(file.filename)

        # Check file size by reading content
        content = await file.read()
        file_size = len(content)

        # Validate file
        is_valid, error_msg = video_processor.validate_file(filename, file_size)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)

        # Generate video ID
        video_id = video_processor.create_video_id()

        # Save file to temp directory
        temp_dir = Path(tempfile.gettempdir()) / "pose_videos"
        temp_dir.mkdir(exist_ok=True)
        filepath = temp_dir / f"{video_id}_{filename}"

        with open(filepath, "wb") as f:
            f.write(content)

        # Register video
        state = video_processor.register_video(video_id, filename, filepath)

        return VideoUploadResponse(
            video_id=video_id,
            filename=filename,
            status="uploaded",
            message="Video uploaded successfully",
            file_size_bytes=file_size,
        )

    @app.post("/videos/{video_id}/process")
    async def start_video_processing(video_id: str):
        """Start processing an uploaded video."""
        state = video_processor.get_video(video_id)
        if not state:
            raise HTTPException(status_code=404, detail="Video not found")

        if state.status != "pending":
            raise HTTPException(
                status_code=400,
                detail=f"Video already {state.status}"
            )

        success = video_processor.start_processing(video_id)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to start processing")

        return {"video_id": video_id, "status": "processing", "message": "Processing started"}

    @app.get("/videos/{video_id}/status", response_model=VideoProcessingStatus)
    async def get_video_status(video_id: str):
        """Get video processing status and progress."""
        state = video_processor.get_video(video_id)
        if not state:
            raise HTTPException(status_code=404, detail="Video not found")

        return VideoProcessingStatus(
            video_id=state.video_id,
            status=state.status,
            total_frames=state.total_frames,
            processed_frames=state.processed_frames,
            percentage_complete=state.percentage_complete,
            current_action=state.current_action,
            error_message=state.error_message,
            started_at=state.started_at,
            completed_at=state.completed_at,
        )

    @app.get("/videos/{video_id}/results")
    async def get_video_results(video_id: str):
        """Get detection results for a processed video."""
        state = video_processor.get_video(video_id)
        if not state:
            raise HTTPException(status_code=404, detail="Video not found")

        if state.status == "processing":
            raise HTTPException(status_code=400, detail="Video is still processing")

        if state.status == "error":
            raise HTTPException(status_code=500, detail=state.error_message)

        processing_time = 0.0
        if state.started_at and state.completed_at:
            processing_time = state.completed_at - state.started_at

        return VideoDetectionResults(
            video_id=state.video_id,
            filename=state.filename,
            total_frames=state.total_frames,
            fps=state.fps,
            duration_seconds=state.duration_seconds,
            processing_time_seconds=processing_time,
            action_counts=state.action_counts,
            action_durations=state.action_durations,
            frames=[
                FrameDetectionResult(**f) for f in state.frames_results[:100]  # Limit to first 100 frames
            ],
        )

    @app.get("/videos/{video_id}/export")
    async def export_video_results(video_id: str, format: str = "json"):
        """Export detection results as JSON or CSV file."""
        state = video_processor.get_video(video_id)
        if not state:
            raise HTTPException(status_code=404, detail="Video not found")

        if state.status != "completed":
            raise HTTPException(
                status_code=400,
                detail=f"Video processing not completed. Current status: {state.status}"
            )

        # Prepare export data
        export_data = {
            "video_id": state.video_id,
            "filename": state.filename,
            "total_frames": state.total_frames,
            "fps": state.fps,
            "duration_seconds": state.duration_seconds,
            "action_counts": state.action_counts,
            "action_durations": state.action_durations,
            "frames": state.frames_results,
        }

        # Create export file
        export_dir = Path(tempfile.gettempdir()) / "pose_exports"
        export_dir.mkdir(exist_ok=True)

        if format.lower() == "csv":
            # Export as CSV (summary + frame data)
            csv_path = export_dir / f"{video_id}_results.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "frame_number", "timestamp", "action", "confidence",
                    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"
                ])
                for frame in state.frames_results:
                    for det in frame.get("detections", []):
                        for action in frame.get("actions", []):
                            bbox = det.get("bbox", [0, 0, 0, 0])
                            writer.writerow([
                                frame["frame_number"],
                                frame["timestamp"],
                                action.get("action", ""),
                                action.get("confidence", 0),
                                bbox[0], bbox[1], bbox[2], bbox[3]
                            ])

            return FileResponse(
                csv_path,
                filename=f"{state.filename}_results.csv",
                media_type="text/csv",
            )
        else:
            # Export as JSON
            json_path = export_dir / f"{video_id}_results.json"
            with open(json_path, "w") as f:
                json.dump(export_data, f, indent=2)

            return FileResponse(
                json_path,
                filename=f"{state.filename}_results.json",
                media_type="application/json",
            )

    @app.delete("/videos/{video_id}")
    async def delete_video(video_id: str):
        """Delete a video and its results."""
        state = video_processor.get_video(video_id)
        if not state:
            raise HTTPException(status_code=404, detail="Video not found")

        success = video_processor.cleanup_video(video_id)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to delete video")

        return {"message": f"Video {video_id} deleted successfully"}

    @app.get("/videos")
    async def list_videos():
        """List all uploaded videos."""
        videos = []
        for video_id, state in video_processor.videos.items():
            videos.append({
                "video_id": state.video_id,
                "filename": state.filename,
                "status": state.status,
                "total_frames": state.total_frames,
                "processed_frames": state.processed_frames,
            })
        return {"videos": videos}


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    config = get_config()
    uvicorn.run(
        "main:create_app",
        host=config.server.host,
        port=config.server.port,
        factory=True,
        reload=True,
    )