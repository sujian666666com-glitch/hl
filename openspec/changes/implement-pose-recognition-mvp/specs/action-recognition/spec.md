## ADDED Requirements

### Requirement: Multi-Person Tracking
The system SHALL track multiple people (2-5) simultaneously using tracking-by-detection, maintaining stable person IDs across frames.

#### Scenario: Person enters frame
- **WHEN** a new person enters the camera view
- **THEN** the system assigns a unique ID and maintains it while the person remains visible

#### Scenario: Person temporarily occluded
- **WHEN** a tracked person becomes temporarily occluded by another object or person
- **THEN** the system maintains the same ID when the person reappears within a configurable timeout

#### Scenario: Person leaves frame
- **WHEN** a tracked person leaves the camera view
- **THEN** the system removes the tracking ID after a configurable timeout period

### Requirement: Action Category Classification
The system SHALL classify at least 8 action categories: standing/walking, running, jumping, squatting, lunging, push-ups, sit-ups, and arm swinging.

#### Scenario: Classify standing/walking
- **WHEN** a person is standing still or walking normally
- **THEN** the system outputs action label "standing/walking" with confidence score

#### Scenario: Classify running
- **WHEN** a person is running with periodic leg movement
- **THEN** the system outputs action label "running" with confidence score

#### Scenario: Classify jumping
- **WHEN** a person performs a jump with airborne phase
- **THEN** the system outputs action label "jumping" with confidence score

#### Scenario: Classify squatting
- **WHEN** a person performs squat repetitions
- **THEN** the system outputs action label "squatting" with confidence score

#### Scenario: Classify lunging
- **WHEN** a person performs lunge exercises
- **THEN** the system outputs action label "lunging" with confidence score

#### Scenario: Classify push-ups
- **WHEN** a person performs push-up repetitions
- **THEN** the system outputs action label "push-ups" with confidence score

#### Scenario: Classify sit-ups
- **WHEN** a person performs sit-up repetitions
- **THEN** the system outputs action label "sit-ups" with confidence score

#### Scenario: Classify arm swinging
- **WHEN** a person performs rapid arm movements
- **THEN** the system outputs action label "arm swinging" with confidence score

### Requirement: Keypoint Feature Extraction
The system SHALL extract features from keypoint sequences including joint angles, velocities, and spatial relationships.

#### Scenario: Joint angle calculation
- **WHEN** keypoint sequence is processed
- **THEN** the system calculates joint angles (knee, hip, elbow, shoulder) for each frame

#### Scenario: Velocity feature calculation
- **WHEN** keypoint sequence is processed
- **THEN** the system calculates keypoint velocities (first derivative) and accelerations (second derivative)

#### Scenario: Spatial relationship features
- **WHEN** keypoint sequence is processed
- **THEN** the system calculates relative distances (wrist-to-shoulder, ankle-to-hip) for action recognition

### Requirement: Keypoint Normalization
The system SHALL normalize keypoint coordinates to be invariant to camera distance and person position.

#### Scenario: Pelvis center normalization
- **WHEN** keypoints are extracted for action recognition
- **THEN** coordinates are normalized relative to pelvis center (midpoint of left and right hip)

#### Scenario: Torso scale normalization
- **WHEN** keypoints are extracted for action recognition
- **THEN** coordinates are scaled by torso length (shoulder-to-hip distance) for size invariance

### Requirement: Temporal Windowing
The system SHALL maintain sliding windows of keypoint sequences for each tracked person, with configurable window sizes per action type.

#### Scenario: Window buffer management
- **WHEN** new keypoints are detected for a tracked person
- **THEN** the system appends to that person's sliding window buffer

#### Scenario: Window size configuration
- **WHEN** action classification is requested
- **THEN** the system uses the appropriate window size for the target action type (16-64 frames)

#### Scenario: Low confidence keypoint handling
- **WHEN** a keypoint has low confidence score
- **THEN** the system masks or interpolates the keypoint in the feature sequence

### Requirement: Action Classification Model
The system SHALL provide a temporal classification model (TCN, GRU, or ST-GCN) that takes keypoint sequences and outputs action labels.

#### Scenario: Model inference on keypoint window
- **WHEN** a complete sliding window is available
- **THEN** the model outputs probability distribution over action categories

#### Scenario: Rule-based fallback
- **WHEN** the learning model confidence is below threshold
- **THEN** the system falls back to rule-based classification using angle thresholds and state machines