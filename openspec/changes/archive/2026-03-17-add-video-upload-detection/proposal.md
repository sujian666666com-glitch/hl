# Change: Add Video Upload Detection Feature

## Why
Users need a web interface to upload video files for pose detection and action recognition, instead of only using live camera feeds. This enables:
- Processing pre-recorded fitness/exercise videos
- Analyzing sports training recordings
- Batch processing of multiple video files
- Reviewing and exporting detection results

## What Changes
- Add video file upload endpoint with size and format validation
- Add video processing pipeline with progress tracking
- Add video processing status API for real-time progress updates
- Add video detection results storage and retrieval
- Add video upload web interface component

## Impact
- Affected specs:
  - `specs/video-upload/spec.md` (NEW)
- Affected code:
  - `src/app/main.py` - Add video upload endpoints
  - `src/app/schemas.py` - Add video upload schemas
  - `src/ui/streamlit_app.py` - Enhance video file handling
  - `demo_with_upload.py` - Reference implementation

## Related
- Extends existing deployment spec requirement "Input Source Configuration - Video file input"
- Integrates with existing analytics and export capabilities