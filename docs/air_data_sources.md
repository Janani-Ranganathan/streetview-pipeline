# Air layer

## Method: background air plus street traffic (works in any city with a station)
- Background: PM2.5 and NO2 from the nearest OpenAQ stations for the filming day (22 Nov 2026). Scripts `1_find_stations.py` and `2_station_day.py`. The value is the same on every segment, because a station is far wider than a street. CHECK: add the station names and the PM2.5 and NO2 values you saw.
- Route step: `3_route_air.py` attaches the background to each street segment and `4_road_distance.py` adds the distance to the road network. CHECK: confirm the road distance is from OSM road class.
- Street traffic: only moving vehicles add air pollution, so parked vehicles must not count. Vehicles are tracked in the video (`5_track_vehicles.py`, `6_vehicles_by_segment.py`, `7_segment_windows.py`, `8_vehicle_motion.py`).
- Parked or moving: a vehicle is parked when nobody is on or in it. Occupied vehicles count as traffic even when stopped. Clues for "occupied" are in scripts 10 to 17 (rider clue, flow clue, position clue, lateral speed, rider geometry). `18_occupied_final.py` gives the final rule (rider geometry >= 0.3).
- Review sheets (`9_review_sheets.py`, `15_moments.py`, `16_flagged_list.py`) were made for hand checking.
- Output: `19_pilot_air_table.py` writes `air_pilot.csv`, one row per segment with background values and traffic bands. Bands come from hand-counted occupied bikes per 100 m (21 riders counted by hand).
- Scripts are in `code/4_hazards/air/`.

## No street-level sensor
- No PM2.5 sensor was available. The pilot uses a free route: background from stations plus a traffic score. The rank between streets comes from traffic only.

## video5 result (13 segments)
- Four short segments (under 30 m filmed) are not rated.
- The pilot map is in the QGIS project `heat_check`, layer "air bands", colours by traffic band.

## Known limits
- Background values are identical on every segment.
- The automatic rider rule is a lower bound. Hand counts exist for the pilot only.
- Bikes only. Cars, buses and trucks are not weighted by emission.
- One day, one video.

## Next
- Find street-level air for the actual route (no sensor yet).
- Build a final automatic parked or occupied classifier, tested on fresh labels.
- Add emission weights by vehicle type.