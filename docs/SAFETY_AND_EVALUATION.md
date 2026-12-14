# Safety, privacy, and evaluation checklist

## Before a pilot
- Obtain written authorization for every camera feed and recording.
- Document the purpose, legal basis, retention period, access roles, and deletion process.
- Avoid face recognition. Do not identify people.
- Restrict access to raw video and evidence; encrypt storage and transport.
- Blur faces and number plates in material used for demos or reports.
- Keep an authorized human reviewer responsible for every flagged event.
- Never issue fines or take enforcement action from this prototype's output alone.
- A no-helmet flag means the helmet model saw a bare head on repeated frames.
  It is not proof that a rider was unhelmeted, and it can miss a helmet that is
  small, dark, or turned away from the camera.

## Evaluate before deployment
Create a manually reviewed test set representing daytime, night, rain, glare,
occlusion, different camera angles, vehicle sizes, and traffic density. Measure:
- Precision = true positive flags / all flags
- Recall = true positive flags / all actual violations
- False flags per camera-hour
- Missed events by condition and vehicle type

Report confidence intervals and results per camera/condition. Set a minimum performance
threshold with the responsible traffic authority before any operational use.
