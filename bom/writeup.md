# System write-up (draft)

The write-up is finished in Step 9, after the scan results are final. This draft records the design choices behind the BOM.

Search. Six Livox Mid-360 lidars hang from the 12 m catwalk. They compare live returns with the hangar model to find the object and build a coarse occupancy model. This uses only the hangar STL.

Scan. Two MiR600 ground units, each with a lift and a FANUC CRX-20iA/L holding a Zivid 2+ M130, scan the sides and underside at about 1 m standoff. A Zivid 2+ L110 on the crane sensor head scans the top surfaces.

Poses. Three Leica AT960 trackers follow a T-Mac on each moving head, giving 6-DoF camera poses without ground truth. ICP refines the stitch.

Cost. Most of the cost is the laser trackers. They are the premium item that makes millimetre stitching possible at hangar scale. Renting them is the cheaper route for a single scan.

Sensor count: 6 lidars + 1 + 2 Zivid cameras + 3 trackers + 4 safety lidars + 4 depth cameras built into the MiR600s = 20 of 20.
