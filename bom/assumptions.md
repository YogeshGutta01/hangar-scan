# Assumptions and exclusions

## Scope

The overhead crane is already in the hangar, and the BOM does not include its price. The BOM includes only the parts that the system adds to the crane: the sensor head frame and battery, the hoist re-reeving kit, the hoist encoder and a load test after the modification, which the crane's service provider does. The total does not include facility power, charging outlets, transport, import duties or sales tax.

The total also does not include integration labour: software, robot missions and commissioning. There is no arm to program and no tracker or target setup, so as an approximate value we assume 300 to 700 hours of engineer time at $150 per hour, which adds $45,000 to $105,000.

## Prices and ranges

Prices in euros are converted at 1.0855 US dollars per euro, the ECB reference rate for 10 December 2026. Where a line has two or more prices, they set its low and high values. The Leica RTC360 is priced as a verified used unit with warranty (EUR 37,000), the same way the GMR sample prices its FANUC arm secondhand; the high value is a dearer used or demo listing, and a new unit lists at about $96,000. Lines labelled estimate or quote required have no public price; their notes give the basis. Fabricated parts are priced as materials plus outside fabrication, with no in-house labour. Lines marked "GMR sample BOM" reuse the sample's price for the same part.

## Technical assumptions

Examine these before buying hardware. First, the RTC360 battery charge time is not on the datasheet; we assume 2 h and model a 60 s hot-swap of the GEB361 pair, so the scanners never wait on charging during a run. Second, the RTC360 on the crane head is mounted upside down with its tilt compensator off; Leica should confirm this mounting. Third, each MiR600 carries a lift column, mount and scanner of well under 100 kg against a 600 kg rating, but there is no tip-over analysis yet with the column at full 1.4 m stroke. For this reason the units drive at no more than 1 m/s and scan only when stopped. Fourth, the crane head pose comes from the crane's own encoders plus the added hoist encoder; we model 5 mm horizontal and 3 mm vertical error, which the ICP registration then removes.

Each MiR600 has its built-in safety system: two SICK microScan3 safety laser scanners and two RealSense D435 depth cameras, plus four hard-wired e-stops and one wireless e-stop for the cell. The crane follows the hangar's existing crane safety rules.

## Excluded from the total

- Overhead crane of the hangar (facility equipment that is already installed)
- Facility power and charging outlets
- Integration labour: software, robot missions and commissioning
- Transport, import duties and sales tax

## Exchange rate source

1.0855 USD per EUR, ECB euro reference rate, 10 December 2026.
