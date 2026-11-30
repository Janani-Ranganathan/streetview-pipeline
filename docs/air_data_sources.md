# Air layer: data sources, method and limits (pilot, video5)

Pilot route: Nanganallur, Chennai. Filmed 22 Nov 2026, about 13:04 to 13:05 (clip about 2:20, 13 route segments).
Code: `code/4_hazards/air/` on branch `air-layer`.

## What this layer gives

One row per street segment (joined by `segment_id`) with two parts:

1. A background pollutant value for the route (same for every segment).
2. A rough traffic band for each segment, from occupied vehicles per 100 m.

The layer does **not** give a measured pollution value for each street. The bands rank how busy a segment was with riders and drivers at the time of filming.

## Part 1: background air

| Pollutant | Value | Source | Time |
|---|---|---|---|
| PM2.5 | 58.2 µg/m3 | OpenAQ, 1 station | 22 Nov 2026, 13:00 |
| NO2 | 12.2 ppb | OpenAQ, 2 stations | 22 Nov 2026, 13:00 |

The key is read from the terminal variable `OPENAQ_API_KEY`. It is never stored in a file.
Columns in `air_pilot.csv`: `pm25_bg_ugm3`, `no2_bg_ppb`.

## Part 2: street traffic

**Definition.** A vehicle counts as traffic when somebody is on it or in it, moving or stopped (an idling engine still pollutes). A vehicle with nobody on or in it counts as parked and is left out.

**Pilot count.** I counted occupied vehicles by hand in the video, segment by segment (file `data/chennai/weekend/midday/video5/hand_counts.csv`). Result: 21 occupied bikes, 0 occupied cars, autos or trucks. In `nang_0941` there are 4 cars where I could not see the inside. They are listed in `cars_unseen` and left out of the count, so that band could be higher.

**Band rule.** Occupied bikes per 100 m of covered street:

| Band | Rule |
|---|---|
| high | 6 or more per 100 m |
| mid | 2 to under 6 |
| low | under 2 |
| not rated | under 30 m covered, or no hand count |

The limits 6 and 2 are my own choice for this pilot. They are not taken from a standard.

Band limits are provisional. Splitting the nine rated segments into thirds gives the same bands. `nang_0941` (6.0) and `nang_0037` (2.8) lie close to a limit.

## Pilot result

| segment_id | covered_m | bikes (hand) | rule bikes | per 100 m | band |
|---|---|---|---|---|---|
| nang_0045 | 14 | | | | not rated |
| nang_0992 | 20 | | | | not rated |
| nang_0986 | 63 | 3 | 1 | 4.8 | mid |
| nang_0037 | 36 | 1 | 0 | 2.8 | mid |
| nang_0036 | 61 | 0 | 0 | 0.0 | low |
| nang_0941 | 84 | 5 | 2 | 6.0 | high |
| nang_0946 | 27 | | | | not rated |
| nang_1344 | 21 | | | | not rated |
| nang_2104 | 78 | 3 | 1 | 3.8 | mid |
| nang_0359 | 119 | 1 | 1 | 0.8 | low |
| nang_0340 | 69 | 0 | 0 | 0.0 | low |
| nang_0106 | 65 | 5 | 1 | 7.7 | high |
| nang_0105 | 40 | 3 | 1 | 7.5 | high |

Totals: 21 bikes by hand, 7 by the automatic rule.

## The automatic rule (and why it is only a lower bound)

The pipeline needs to run on many videos, so I tried to separate occupied from parked vehicles automatically.

**Four motion clues were tested and dropped.** Growth of the box height over time, optical flow against the road, position in the frame, and sideways pixel speed. All four failed on my labels. Reason: the phone was in my shirt pocket, rolled about 20 degrees and tilted up (half the frame is sky), so the camera motion cannot be separated from the vehicle motion.

**Rider rule (kept).** A motorcycle track counts as occupied when a person box sits on top of the vehicle box in at least 30 percent of its frames. The tests are overlap of at least 0.5, person centre inside the vehicle box, person top above the vehicle top, small sideways offset, a visible gap between feet and vehicle bottom, and person height not above 1.3 times the vehicle height. Code: `17_rider_geometry.py`, `18_occupied_final.py`.

**How well it works on my hand labels.** 6 of the 7 flagged tracks were right. It found about 6 of the 21 riders. So it is a safe lower bound and it misses most riders. Part of the gap comes from the definition: the rule only looks at tracks tall enough to count (height of 100 px or more).

## Limits to state when presenting

- The background is one value for the whole route, so segments do not differ in pollutant level.
- The traffic bands rest on 21 hand-counted riders. They are rough.
- Band limits (6 and 2 per 100 m) are my choice and provisional. A split into thirds gives the same bands, but two segments lie close to a limit.
- The rule thresholds were set after I had seen the 14 labelled vehicles, so the accuracy numbers above are optimistic.
- Cars and other vehicle types are not classified by the rule. In this pilot window nearly all moving traffic was two-wheelers.
- Four segments under 30 m are not rated.
- Track `#335` may be a duplicate of `#327`.
- One short clip on one weekend midday. No claim is made about other times or days.

## For the real route

- Film with the phone fixed, level and forward-facing (chest or handlebar mount). This alone should make motion clues usable again.
- Street-level air needs a measurement or a model. Options: a portable PM2.5 sensor on a ride, or the Google Air Quality API (about 500 m cells, hourly, history of 30 days only, so data for a given day must be pulled within a month).
- Train an occupied/parked classifier on hand labels, combining the rider rule with brake lights, blur and the context of parked rows.
- Later: test whether more moving vehicles go with fewer pedestrians and fewer women, and whether parked vehicles block footpaths.

## References

- MDPI Electronics 2024, 13(20), 4097: same-lane vehicle detection on dashcam video, forward windscreen view.
- YOLOv8-Dashcam-Analyzer (GitHub): simple centre-of-frame rule for cars and persons.