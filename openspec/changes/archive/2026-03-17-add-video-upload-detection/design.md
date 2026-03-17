## Context
This design covers the video upload and detection feature for the Pose Action MVP system. Users need to upload video files through a web interface, process them for pose detection and action recognition, and view/export results.

**Constraints:**
- Maximum video file size: 500MB
- Supported formats: MP4, AVI, MOV, MKV, WEBM
- Processing should not block the main application
- Results should be persistable and exportable

**Use Cases:**
- Fitness trainer uploading recorded workout videos for analysis
- Sports coach reviewing athlete training recordings
- Rehabilitation therapist analyzing patient exercise videos

## Goals / Non-Goals

**Goals:**
- Enable video file upload via web interface
- Process uploaded videos with pose detection and action recognition
- Display processing progress in real-time
- Store and retrieve detection results
- Export results in standard formats

**Non-Goals:**
- Real-time video streaming upload (already handled by camera mode)
- Cloud storage integration (local processing only for MVP)
- Video editing capabilities
- Multi-video batch processing queue (future enhancement)

## Decisions

### Decision 1: Video Upload Architecture
**Choice:** Direct file upload to server temporary storage with streaming processing
**Rationale:** Simple implementation, suitable for MVP. Files are processed immediately after upload.
**Alternatives Considered:**
- Chunked upload: More complex, needed only for very large files
- Cloud storage (S3): Adds external dependency, not needed for local-first MVP

### Decision 2: Processing Pipeline
**Choice:** Synchronous processing with progress tracking via polling API
**Rationale:** Simple to implement, provides user feedback during processing.
**Alternatives Considered:**
- Async background jobs (Celery): Overkill for MVP, adds complexity
- WebSocket streaming: Already available for camera mode, can be extended

### Decision 3: Results Storage
**Choice:** In-memory results during processing, optional export to file
**Rationale:** MVP focuses on immediate viewing and export. Database persistence can be added later.
**Alternatives Considered:**
- Database storage: Adds complexity, not critical for demo
- File-based cache: Requires cleanup management

### Decision 4: Web Interface
**Choice:** Dual approach:
1. Streamlit demo app (rapid prototyping)
2. Flask web interface (standalone deployment)

**Rationale:** Streamlit for quick demos, Flask for production-ready web interface.
**Alternatives Considered:**
- React SPA: Requires separate frontend project
- FastAPI + Jinja2: More complex than Flask for simple demo

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| Large video files consume memory | Implement frame-by-frame processing without loading entire video |
| Processing blocks server | Use streaming response, limit concurrent uploads |
| Storage cleanup | Use temp directory with automatic cleanup |
| Upload validation bypassed | Server-side format and size validation |

## Migration Plan
This is an additive feature, no migration needed.

**Rollout:**
1. Add basic upload endpoint and validation
2. Add processing pipeline with progress tracking
3. Add results API and export
4. Integrate with web interface