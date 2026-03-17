## ADDED Requirements

### Requirement: Action Statistics Aggregation
The system SHALL aggregate statistics for each tracked person including total duration, action count, and percentage breakdown by action type.

#### Scenario: Duration tracking
- **WHEN** a person performs actions over time
- **THEN** the system records total duration for each action type

#### Scenario: Action percentage calculation
- **WHEN** statistics are requested
- **THEN** the system calculates percentage of time spent in each action category

#### Scenario: Multi-person statistics
- **WHEN** multiple people are tracked
- **THEN** the system maintains separate statistics for each person ID

### Requirement: Repetition Counting
The system SHALL count repetitions for periodic actions such as squats, push-ups, sit-ups, and lunges.

#### Scenario: Squat repetition count
- **WHEN** a person performs squat exercises
- **THEN** the system counts the number of completed squat repetitions

#### Scenario: Push-up repetition count
- **WHEN** a person performs push-up exercises
- **THEN** the system counts the number of completed push-up repetitions

#### Scenario: State transition detection
- **WHEN** an action transitions between up and down states
- **THEN** the system detects the transition and increments repetition count

### Requirement: Real-Time Visualization Overlay
The system SHALL overlay skeleton, bounding boxes, person IDs, and action labels on the video stream in real-time.

#### Scenario: Skeleton overlay
- **WHEN** pose detection outputs keypoints
- **THEN** the system draws skeleton connections on the video frame

#### Scenario: Action label overlay
- **WHEN** action classification outputs a label
- **THEN** the system displays the action label and confidence near the person's bounding box

#### Scenario: Person ID display
- **WHEN** tracking assigns an ID
- **THEN** the system displays the ID number near the person's bounding box

### Requirement: Dashboard Visualization
The system SHALL provide a dashboard showing action distribution, timeline, and statistics in real-time.

#### Scenario: Action distribution chart
- **WHEN** the dashboard is active
- **THEN** the system displays a pie or bar chart showing current action distribution

#### Scenario: Action timeline
- **WHEN** the dashboard is active
- **THEN** the system displays a timeline/Gantt chart showing action sequences over time

#### Scenario: Repetition counter display
- **WHEN** periodic actions are detected
- **THEN** the dashboard displays current repetition counts for each person

### Requirement: Report Export
The system SHALL support exporting reports in CSV, JSON, HTML, and PDF formats.

#### Scenario: CSV export
- **WHEN** user requests statistics export
- **THEN** the system generates a CSV file with action statistics and events

#### Scenario: JSON export
- **WHEN** user requests raw data export
- **THEN** the system generates a JSON file with detailed action events and timestamps

#### Scenario: HTML report
- **WHEN** user requests interactive report
- **THEN** the system generates an HTML file with embedded interactive charts

#### Scenario: PDF report
- **WHEN** user requests static report
- **THEN** the system generates a PDF file with summary statistics and charts

### Requirement: Confidence Quality Metrics
The system SHALL track and report keypoint detection quality including average confidence and dropout rate.

#### Scenario: Average confidence display
- **WHEN** statistics are calculated
- **THEN** the system reports average keypoint confidence across the session

#### Scenario: Dropout rate detection
- **WHEN** keypoint confidence is consistently low
- **THEN** the system alerts about potential occlusion or detection issues