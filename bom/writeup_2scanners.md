# System write-up (2-scanner variant)

This variant is the same system with one ground unit instead of two: the crane head and one MiR600 each carry a Leica RTC360. The code is the same; run it with `python run.py --object object.stl --ground-units 1`. Everything below that is not stated as different applies unchanged.

## Design in one paragraph

The system has three layers. Six Livox Mid-360 lidars on the 12 m catwalk watch the whole floor, find the object and build a coarse 10 cm model of it, including which space has never been seen. Two Leica RTC360 terrestrial laser scanners then scan it: one rides a MiR600 mobile robot on an Ewellix LIFTKIT lift column (scanner from 1.4 m to 2.8 m), and one hangs upside down under the hangar crane's trolley for the top surfaces. Each scan is registered to the hangar itself (walls, floor, catwalks, crane runways) using the hangar STL, which is the one file the pipeline may read, so no laser trackers, targets or ground-truth poses are needed. The scans are merged tile by tile into one PLY in the hangar frame.

## Why laser scanners

The coverage score counts a surface point only when a measured point lies within 3 mm of it. That needs point spacing of about 3 to 5 mm and noise well under 3 mm over the whole object. An area camera on an arm meets this but sees about 1 m² per shot, so a 787 (about 2,100 m² of surface) needs thousands of shots, plus a tracker system to know each camera's pose. One RTC360 setup at its "3 mm at 10 m" setting measures every surface within about 18 m at that spacing, at 2 million points per second, in about 3 minutes. Two scanners working in parallel finish a 787 in 37.5 minutes. An earlier version of this design (arm-mounted Zivid cameras and three Leica AT960 trackers) scored 31% at 3 mm on the 787 in 255 minutes. It cost $1.05 M against $0.32 M now.

## Autonomy and safety

Nothing is scripted per object. The stations are planned from what the overview lidars saw: a greedy cover picks the station that adds the most not-yet-covered surface per second of work, at the 3 mm or 6 mm setting, counting a surface only within the range where that setting keeps the spacing near 3 mm. The plan is balanced between the crane and the ground unit. A ground unit drives only through space the sensors have seen empty, and raises its column only where the space above was seen empty. Under an aircraft the overview lidars see little, so a second planning round runs after the first scans: the space they saw through becomes drivable, and the unit goes under the wings and fuselage. The simulator checks every robot body against the true object and hangar every 0.25 m and at every scan (the crane head works above 17 m, far over the top of a raised column at about 2.7 m, so it cannot touch the ground unit). A contact would be logged and shown in the viewer (rule 17). All runs so far have had zero contacts. Batteries are modelled for the MiR600 (8.3 h, 45 min charge) and for each RTC360 (4 h per pair of GEB361s; at 15% the pair is hot-swapped for the charged spare pair in 60 s).

## Realistic tolerances

Sensor noise is set worse than the datasheets: RTC360 range noise is doubled (the datasheet figure is for a white target) and grows at grazing angles. There is also a per-scan range offset (1 mm + 10 ppm) and an 18" angular error. Ground-unit odometry puts a scan 10 to 35 mm off, and the crane encoders a few millimetres plus sway. Registration to the hangar removes these: in simulation the scan poses come out 0.25 mm from the truth on average (worst 0.7 mm).

## Results

| Object | Coverage at 3 mm | At 100 mm | RMS | Time | Collisions |
| --- | --- | --- | --- | --- | --- |
| Boeing 787-10 | 79.7% | 96.5% | 1.20 mm | 37.5 min | 0 |
| Tilted plate, 4.4 m | 94.5% | 100% | 1.06 mm | 24.8 min | 0 |

What is left on the 787 is mostly surface that no floor or crane position can see at 3 mm spacing: deep inside the engine nacelles and gear bays, and surfaces seen only at grazing angles.

## Cost

The total is $206 k (range $180 k to $267 k), about $114 k less than the 3-scanner design ($320 k) and $130 k below GMR's $336 k sample design. The two RTC360s are priced as verified used 2024 units with warranty (secondhand prices are allowed by the rules); new, they list at $96 k each. They are the premium item, and the Notes column explains why. Cost against time: with one ground unit the planner gives the crane head more of the work (8 crane stations against 5), so the 787 takes 37.5 min instead of about 27 min, and coverage at 3 mm comes out slightly higher in this run (79.7%). The 3-scanner design buys speed; this variant buys the same coverage for about two thirds of the price.

## Sensor count

6 Livox Mid-360 + 2 Leica RTC360 + 2 SICK microScan3 and 2 Intel RealSense D435 (built into the MiR600) = 12 of the 20 allowed.
