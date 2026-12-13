# System write-up

## Architecture

The system has three layers. Six Livox Mid-360 lidars on the 12 m catwalk watch the whole floor, find the object and build a coarse 10 cm model of it, including which space has never been seen. Three Leica RTC360 terrestrial laser scanners then scan it: two ride MiR600 mobile robots on Ewellix LIFTKIT lift columns (scanner from 1.4 m to 2.8 m), and one hangs upside down under the hangar crane's trolley for the top surfaces. Each scan is registered to the hangar itself (walls, floor, catwalks, crane runways) using the hangar STL, which is the one file the pipeline may read, so no laser trackers, targets or ground-truth poses are needed. The scans are merged tile by tile into one PLY in the hangar frame.

## Why laser scanners

The coverage score counts a surface point only when a measured point lies within 3 mm of it. That needs point spacing of about 3 to 5 mm and noise well under 3 mm over the whole object. An area camera on an arm meets this but sees about 1 m² per shot, so a 787 (about 2,100 m² of surface) needs thousands of shots, plus a tracker system to know each camera's pose. One RTC360 setup at its "3 mm at 10 m" setting measures every surface within about 18 m at that spacing, at 2 million points per second, in about 3 minutes. Three scanners working in parallel finish a 787 in about 30 minutes. An earlier version of this design (arm-mounted Zivid cameras and three Leica AT960 trackers) scored 31% at 3 mm on the 787 in 255 minutes. It cost $1.05 M against $0.32 M now.

## Scan strategy, autonomy and safety

Nothing is scripted per object. The stations are planned from what the overview lidars saw: a greedy cover picks the station that adds the most not-yet-covered surface per second of work, at the 3 mm or 6 mm setting, counting a surface only within the range where that setting keeps the spacing near 3 mm. The plan is balanced between the crane and the two ground units. A ground unit drives only through space the sensors have seen empty, and raises its column only where the space above was seen empty. Under an aircraft the overview lidars see little, so a second planning round runs after the first scans: the space they saw through becomes drivable, and the units go under the wings and fuselage. The two ground units share their commanded routes through the fleet manager: before each drive a unit waits until the other's route keeps 0.4 m clear of its path and of its next station for the length of a scan. The simulator checks every robot body against the true object and hangar every 0.25 m and at every scan, and replays both ground units on the shared clock to check them against each other every 0.5 s (the crane head works above 17 m, far over the top of a raised column at about 2.7 m). A contact would be logged and shown in the viewer (rule 17). All runs so far have had zero contacts. Batteries are modelled for the MiR600 (8.3 h, 45 min charge) and for each RTC360 (4 h per pair of GEB361s; at 15% the pair is hot-swapped for the charged spare pair in 60 s).

## Position estimation

No ground-truth pose is used. Each ground unit knows its pose from MiR600 odometry and its own navigation (modelled with the GMR sample's noise: 15 mm and 0.2 deg per station, plus 2 mm height and 0.02 deg tilt), and the lift column's encoder gives the scanner height. The crane head's pose comes from the bridge, trolley and hoist encoders (5 mm, 3 mm and 0.1 deg after the sway settles). These estimates are only the starting point: each scan is then aligned to the hangar itself, below.

## Registration and merging

Every RTC360 scan sees much of the hangar (floor, walls, catwalks, crane runways) as well as the object. The pipeline crops the hangar part of each scan, takes the hangar STL (the one file it may read) as the reference, and aligns the scan to it with point-to-plane ICP in three steps (0.30 m, 0.05 m and 0.02 m correspondence distance). A scan is accepted only if most of its structure points land within 0.10 m of the hangar and the correction stays under 0.3 m and 2 deg; otherwise the odometry pose is kept. Because every scan is tied to the same fixed hangar, scans from the crane and from the ground units line up in one frame with no targets, trackers or fiducials; in simulation the poses come out 0.25 mm from the truth on average (worst 0.7 mm). The aligned scans are then merged tile by tile (2 m cubes): each tile gathers the points of the scans that reach into it, removes the hangar structure (points within 5 cm of the hangar STL), thins to 3 mm voxels, drops statistical outliers and is appended to the PLY, so a whole aircraft (about 165 million points) fits in memory.

## Realistic tolerances

Sensor noise is set worse than the datasheets: RTC360 range noise is doubled (the datasheet figure is for a white target) and grows at grazing angles. There is also a per-scan range offset (1 mm + 10 ppm) and an 18" angular error. Ground-unit odometry puts a scan 10 to 35 mm off, and the crane encoders a few millimetres plus sway. Registration to the hangar removes these: in simulation the scan poses come out 0.25 mm from the truth on average (worst 0.7 mm).

## Results

| Object | Coverage at 3 mm | At 100 mm | RMS | Time | Collisions |
| --- | --- | --- | --- | --- | --- |
| Boeing 787-10 | 78.1% | 95.2% | 1.19 mm | 30.4 min | 0 |
| Tilted plate, 4.4 m | 94.8% | 100% | 1.07 mm | 14.9 min | 0 |

What is left on the 787 is mostly surface that no floor or crane position can see at 3 mm spacing: deep inside the engine nacelles and gear bays, and surfaces seen only at grazing angles.

## Cost

The total is $320 k (range $281 k to $413 k), below GMR's $336 k sample design. The three RTC360s are $120 k of that. They are priced as verified used 2024 units with warranty, the same way the GMR sample prices its FANUC arm secondhand; new, they list at $96 k each. They are the premium item, and the Notes column explains why: they replace the arms, cameras and trackers, and they set both the coverage and the time. Cost against time: the full 787 takes 30.4 min of robot time and the 4.4 m tilted plate 14.9 min, so the system turns a whole widebody into a 3 mm cloud in about half an hour for about a third of a million dollars. A lower-cost variant with two scanners (crane head and one ground unit, $206 k) is in a separate BOM: it reaches the same coverage (79.7% at 3 mm) but takes 37.5 min.

## Sensor count

6 Livox Mid-360 + 3 Leica RTC360 + 4 SICK microScan3 and 4 Intel RealSense D435 (built into the two MiR600s) = 17 of the 20 allowed.
