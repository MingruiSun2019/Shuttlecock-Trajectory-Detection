# Shuttlecock Trajectory Detection

**Goal.** Track the flight of a shuttlecock launched by a badminton serving machine.

**Method.** The tracker compares consecutive frames from each lens of a stereo camera. It looks for motion near the shuttlecock’s predicted position and filters out small specks. It then combines the two views to find the shuttlecock in 3D. A Kalman filter refines the estimate using a model of the shuttlecock’s flight.

**Outcome.** Each frame pair gives an estimate of the shuttlecock’s 3D position and velocity. Together, these estimates trace its flight across the court.

## Video demo

[![Animated preview of the shuttlecock tracking demo. Click to watch the full video on YouTube.](assets/shuttlecock-tracking.gif)](https://www.youtube.com/watch?v=gMvHZisTrog)

[Jump to the tracking demonstration (3:07–3:20)](https://www.youtube.com/watch?v=gMvHZisTrog&t=187s)
