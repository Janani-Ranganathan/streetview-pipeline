# streetview-pipeline

Part of the thesis **"A Spatial Analytical Framework for Climate Exposure and Women's Presence on Indian Streets"** (IAAC, MUPD 2026-27).
Status: work in progress. Last updated 1 Dec 2026.

## What this does

It turns a street video into a table: how many people are on each street piece, how many of them walk, how many ride a two-wheeler, and the share of visually inferred women, next to the heat (UTCI), tree cover and flood exposure of that street piece. Results are reported only in aggregate.

The goal is one repeatable pipeline that works for any city. The heat, flood and air layers are built for the pilot video, and so are four street-element layers (cars, footpath, trees, obstacles). They join the same table by street piece. Maintenance is planned, with no results yet.

## Pipeline (one video at a time)

| Step | Script | What it does |
|---|---|---|
| 1 | `code/1_detect/track_people.py` | Detects and tracks people with YOLO11s and the BoT-SORT tracker (it corrects for camera movement). Saves every box in every picture, plus the best picture of each person (kept on the local machine only). |
| 2 | `code/1_detect/find_bikes.py` | A second, more sensitive pass for bicycles and motorbikes (confidence 0.1). Bikes under riders are often missed at 0.3. |
| 3 | `code/2_analyse/analyse_tracks.py` | One row per person track. Removes non-people (the videographer's hand, number plates) and tiny far figures. Labels each person walking, on_two_wheeler or unsure, using overlap with bike boxes. |
| 4 | `code/2_analyse/guess_gender.py` | Zero-shot CLIP (ViT-L/14) on the best picture: woman or man, with an "uncertain" zone. |
| 5 | `code/2_analyse/summarise.py` | Counts per group and the women's share as a range. |
| 6 | `code/3_visuals/export_frames.py` | Saves annotated frames of the video into `outputs/frames/`. Local only, because the pictures show real people. |
| 7 | `code/2_analyse/encounters_by_segment.py` | Places every person on a street segment, using the video time and a small anchors file (see "Placing people on the street"). Writes people per 100 m of filmed street. |
| 8 | `code/2_analyse/build_street_table.py` | Joins people counts, heat, canopy and flood into one row per street segment (`street_table.csv`). |
| 9 | `code/3_visuals/export_route_gpkg.py` | Writes the street table onto the street lines for QGIS. A partly filmed segment is cut to the filmed length. |
| 10 | `code/3_visuals/export_encounter_points.py` | One point per person on the street line, for a map coloured by woman, man or uncertain. |

## Heat layer (branch `heat-layer`)

Built after the method of Colaninno et al. (2025): hourly UTCI from the SOLWEIG model, grouped into time windows, per street segment. It is computed once for the whole Nanganallur box (3,626 street segments) and any route inside the box is cut out afterwards. Scripts are in `code/4_hazards/heat/` and run in their own Python 3.12 environment (`requirements-heat.txt`). Data sources, settings, time windows and limits are written in `docs/heat_data_sources.md`.

Windows (Chennai time): morning 6 to 10 am, midday 10 am to 3 pm, afternoon 3 to 5 pm. There is no evening or night window yet, because the model needs sun.

## Flood layer (branch `flood-layer`)

Built from a digital elevation model, so the same method runs in any city. The Copernicus GLO-30 DEM (30 m) is processed once per city window with pysheds. HAND (height above the nearest drainage) and dip depth (how deep water can pond in a hole in the ground) are calculated for every cell, then sampled every 10 m along each street segment. Scripts are in `code/4_hazards/flood/`. Data sources, settings and limits are written in `docs/flood_data_sources.md`.

Per street segment the table gets `hand_median_m`, `hand_min_m` and `dip_max_m`. A low HAND means the street sits close to where water collects.

The Chennai flood zones from the Greater Chennai Corporation (via OpenCity) are used as a check of this method. They are not the main layer, because they exist for Chennai only. They add `flood_class` (none, Very Low to Very High) and `flood_rank` to the table.

## Air layer (branches `air-layer` and `modifiers-layer`)

The third hazard layer. Scripts are in `code/4_hazards/air/`, numbered in run order. `3_route_air.py` writes the background values by `segment_id` and the last script, `19_pilot_air_table.py`, writes the pilot table `air_pilot.csv`. The OpenAQ key is read from the environment variable `OPENAQ_API_KEY` and is never stored in the repo. Sources, steps and limits are written in `docs/air_data_sources.md`.

Per street segment the pilot has two parts:

- **Background air:** PM2.5 and NO2 from OpenAQ stations. The value is the same on every segment, because there is no street-level sensor.
- **Street traffic:** vehicles are counted from the video and grouped into rough bands per 100 m. Only moving or occupied vehicles count as traffic. A parked vehicle is one with nobody on it.

The automatic rule for an occupied bike is `rider_geo >= 0.3`. On video 5 it flagged 7 bikes, while 21 were counted by hand. So the automatic count is a lower bound for occupied bikes, and the pilot bands use the hand counts. Four segments shorter than 30 m are not rated.

## Modifier layers (branch `modifiers-layer`)

Street elements that change how exposed a street is. Scripts are in `code/5_modifiers/`, and the shade scripts are in `code/4_hazards/heat/`. Methods, failed attempts and limits are written in `docs/modifier_layers.md`.

| Step | Script | What it does |
|---|---|---|
| 1 | `1_cars.py` | Counts bikes and 4-wheelers (car, truck, bus together) per segment and per 100 m. Writes `route_cars.csv`. |
| 2, 3 | `2_segment_test.py`, `3_segment_test_mapillary.py` | Test two segmentation models on 6 frames. SegFormer-b0 (Cityscapes) was rejected for footpaths. Mask2Former Swin-Large (Mapillary Vistas) was chosen. |
| 4 | `4_label_footpaths.py` | Click tool: draw the footpath on a frame every 4 s. Saves `footpath_labels.json`. |
| 5 | `5_footpath_learn.py` | Learns "footpath" from the hand-drawn shapes (DINOv2 patch features, Mapillary class shares, position, then a small logistic regression). Tests on held-out frames. |
| 6 | `6_seconds_to_segments.py` | Turns video seconds into route distance and then a street segment. |
| 7 | `7_footpath_trees_by_segment.py` | Applies the learned model to every second. Writes `route_footpath_trees.csv`. |
| 8 | `8_trees_compare.py` | Compares satellite canopy with green view. Writes `trees_compare.csv`. |
| 9 | `9_tree_shade_footpath.py` | Tree shade on the footpath from green view. Tested, did not work on 7 hand-checked frames. Writes `route_tree_shade.csv`. |
| 10 | `10_shade_check_frames.py` | Saves frames for checking shade by eye. |
| heat 11, 12 | `heat/11_solweig_shadow.py`, `heat/12_segment_shade.py` | Modelled midday shade per segment from SOLWEIG (buildings and trees). Writes `route_shade.csv`. |
| 11 | `11_trees_table.py` | Joins canopy, green view, tree shade and modelled shade into `route_trees.csv`. |
| 12 | `12_usable_footpath.py` | Usable footpath share: footpath patches divided by footpath plus vehicle patches touching it. Writes `route_usable_footpath.csv`. |
| 13 | `13_footpath_obstacles.py` | Poles and signs, street furniture, animals and carts near the footpath. Writes `route_footpath_obstacles.csv`. |
| 14 | `14_frontage_vehicles.py` | Building-line rule for parked vehicles. Tested, not used (it flagged almost every vehicle). |
| 15 | `15_obstacles_table.py` | Joins footpath, obstacles and the Cars parked-bike columns into `route_obstacles_table.csv`. |
| 16 | `16_surface_condition.py` | Potholes, standing water and manholes from the segmentation model. Tested, not used. |

**Cars.** Two parked-bike columns are kept: `bikes_no_rider` (automatic, an upper bound for parked bikes) and `parked_bikes_hand` (pilot only, from hand counts). The 4-wheeler column has no parked split.

**Footpath.** Indian footpaths are low and often sit in front of shopfronts, so a generic sidewalk class misses them. The learner was trained on 35 hand-labelled frames of video 5 (15 with a footpath). Three measures per segment: `footpath_present` (share of seconds with a footpath), `footpath_share` (footpath area over ground area in the frame) and usable share (footpath not covered by vehicles). Width in metres is not possible from a shirt-pocket video.

**Obstacles.** Poles, lights and signs, street furniture (bins, benches, boxes, hydrants) and stray animals and slow carts are counted near the footpath, as separate columns. People are not counted. Vehicles near the footpath count as mostly parked, and the Cars parked-bike columns sit beside them in the table.

**Trees.** Four measures are kept side by side: satellite canopy (`canopy_pct`), green view (`green_view`, vegetation share of the frame), tree shade on the footpath (tested, failed) and modelled shade (`modelled_shade_hours`, `modelled_shade_share`). Canopy and green view disagree, because they measure different things.

**Maintenance (planned).** The first test used surface classes from the segmentation model. It fired on coloured objects on the road and missed real damage, so there are no Maintenance results. Hand labels are the next step.

## Placing people on the street

The videos have no usable GPS, so each video has two small hand-made files in `data/<city>/<day_type>/<time_band>/<video>/`:

- `route_segments.csv`: the street segments of the route, in order, found from landmarks in the video frames. A segment can be marked `partial` when the clip covers only part of it.
- `anchors.csv`: video seconds matched to distance along the route (start, one or more landmarks, end).

The script turns each person's middle time into a distance along the route by a straight line between anchors, and then into a segment. This is the manual part of the pipeline today. A GPS logger app (one point per second) is planned for the next videos, so that anchors can be built automatically.

## Folder layout

Every video gets one row in `data/videos.csv` (city, weekday or weekend, time band, video path, date and start time). Results go to `data/<city>/<day_type>/<time_band>/<video>/` and pictures and maps to `outputs/` with the same path. The scripts find the folder from that table, so you only type the video label.

## How to run

People (main environment):

```
pip install ultralytics transformers opencv-python pandas
python code/1_detect/track_people.py video5
python code/1_detect/find_bikes.py video5
python code/2_analyse/analyse_tracks.py video5
python code/2_analyse/guess_gender.py video5
python code/2_analyse/summarise.py video5
python code/3_visuals/export_frames.py video5 0
```

Heat and street table (heat environment, after the box-wide heat run in `code/4_hazards/heat/`):

```
python code/4_hazards/heat/9_route_heat.py video5
python code/4_hazards/heat/10_route_canopy.py video5
python code/2_analyse/encounters_by_segment.py video5
python code/2_analyse/build_street_table.py video5
python code/3_visuals/export_route_gpkg.py video5
python code/3_visuals/export_encounter_points.py video5
```

Flood (heat environment, once per city window, then per video):

```
python code/4_hazards/flood/4_prepare_dem.py
python code/4_hazards/flood/5_hand_and_dips.py
python code/4_hazards/flood/6_route_dem.py video5
python code/4_hazards/flood/2_route_flood.py video5
python code/2_analyse/build_street_table.py video5
python code/3_visuals/export_route_gpkg.py video5
```

The `2_route_flood.py` line is the Chennai check, so skip it in other cities.

Air (heat environment). Set `OPENAQ_API_KEY` first. `2_station_day.py` takes the local date, the others take the video label:

```
python code/4_hazards/air/1_find_stations.py
python code/4_hazards/air/2_station_day.py 2026-11-22
python code/4_hazards/air/3_route_air.py video5
python code/4_hazards/air/4_road_distance.py video5
python code/4_hazards/air/5_track_vehicles.py video5
python code/4_hazards/air/6_vehicles_by_segment.py video5
python code/4_hazards/air/7_segment_windows.py video5
python code/4_hazards/air/8_vehicle_motion.py video5
```

Then the occupied-vehicle clues and the final table (scripts 9 to 19, same pattern, in number order):

```
python code/4_hazards/air/9_review_sheets.py video5
python code/4_hazards/air/10_rider_clue.py video5
python code/4_hazards/air/17_rider_geometry.py video5
python code/4_hazards/air/18_occupied_final.py video5
python code/4_hazards/air/19_pilot_air_table.py video5
```

Scripts 11 to 16 in that folder are clue and review steps (flow, occupied by segment, position, lateral speed, moments, flagged list). They run the same way, `python code/4_hazards/air/<script>.py video5`.

Modifier layers (run from the repo root):

```
python code/5_modifiers/1_cars.py video5                       # heat environment
python code/5_modifiers/4_label_footpaths.py video5            # main environment, click tool
python code/5_modifiers/5_footpath_learn.py video5             # main environment
python code/5_modifiers/6_seconds_to_segments.py video5        # heat environment
python code/5_modifiers/7_footpath_trees_by_segment.py video5  # main environment
python code/5_modifiers/8_trees_compare.py video5
python code/5_modifiers/9_tree_shade_footpath.py video5
python code/4_hazards/heat/11_solweig_shadow.py                # heat environment, add "test" for a one-hour test
python code/4_hazards/heat/12_segment_shade.py                 # heat environment
python code/5_modifiers/11_trees_table.py video5               # heat environment
python code/5_modifiers/12_usable_footpath.py video5
python code/5_modifiers/13_footpath_obstacles.py video5
python code/5_modifiers/15_obstacles_table.py video5           # heat environment
```

Scripts 14 and 16 (tests) take `video5` the same way. Script 10 takes the video file path instead, for example `python code/5_modifiers/10_shade_check_frames.py "<path to the video>"`. Scripts 8, 9, 11 and 15 use `video5` when no label is given.

The segmentation model (Mask2Former, 866 MB) downloads on first use and needs `scipy`.

The main environment ran on Python 3.14, CPU only. The first run downloads model weights (YOLO11s about 18 MB, CLIP about 1.7 GB). Steps 1 and 2 take a few minutes per video. The other steps take seconds.

## First result: Chennai (Nanganallur), video 5, midday, 2 min 20 s

| Group | People | Women | Men | Uncertain | Women's share |
|---|---|---|---|---|---|
| Walking | 31 | 6 | 20 | 5 | 19% to 35% |
| Unsure | 9 | 1 | 6 | 2 | 11% to 33% |
| On a two-wheeler | 29 | 4 | 20 | 5 | 14% to 31% |

The share is a range: the low end counts uncertain people as men, the high end counts them as women. This clip is a pilot that tests the whole pipeline end to end, and it is too small for a finding. On its route (13 segments, 844 m) midday heat averages 35.9 C and the model gives about 2 C less on the most tree-covered street than on the most open one.

## Rules used so far

- **Countable person:** best picture at least 100 px tall, taller than wide (aspect at least 1.2), seen in at least 5 pictures. This removes hands, plates and far figures.
- **Movement label:** share of a person's pictures where at least 30% of the person's box lies inside a bike box. At least 0.6 gives on_two_wheeler, 0.3 to 0.6 gives unsure, below 0.3 gives walking. The cut points were set by eye on this one video.
- **Gender guess:** probability of "woman" at least 0.65 gives woman, at most 0.35 gives man, anything between gives uncertain.
- **People per 100 m:** countable people on a segment divided by the filmed length of that segment.
- **Occupied bike (air and cars):** `rider_geo >= 0.3`. Segments under 30 m are not rated.
- **Usable footpath share:** footpath patches divided by footpath patches plus vehicle patches within 3 patches of the footpath. Needs at least 3 footpath seconds per segment.

## Known limits

- The videos are 478 x 850 px and came through WhatsApp: no GPS, no recording time, compressed. WhatsApp times are the sender's clock, not filming times.
- The first tracker (ByteTrack) lost people in shaky stretches. BoT-SORT fixed most of that. In an 18 second check, it found 16 of the 22 people counted by eye and both women. People inside shops or autos, and people partly hidden, are still missed.
- A person's position on the street comes from anchors and can be one segment off. Points sit on the street centre line.
- The rider label is roughly 80% right in a visual check. It errs mostly on people standing beside parked scooters.
- The gender guess relies on clothing and view. It is weaker from behind and in dim light.
- Informal visual checks are a draft. A proper labelled validation sample is planned.
- Heat: one mild-season day (22 Nov). A hot-season day (April) is planned. See `docs/heat_data_sources.md` for the other limits.
- Flood: the DEM has 30 m cells, wider than a street, and includes buildings and bridges. The stream rule (1,000 cells) is a first guess and not yet tested. Dip depth has no cut-off yet. On video 5 the HAND ranking matches the Chennai flood zones, but that is 13 segments on one road.
- Air: background values are the same on every segment. Street differences come only from traffic.
- Parked bikes: the automatic rule has low recall (7 flagged, 21 hand counted). Motion, flow and position clues did not separate the 13 hand labels.
- The 4-wheeler column mixes parked and moving vehicles. In video 5 most are probably parked, which is not confirmed.
- Footpath model: tested on 9 held-out frames of one video (IoU 0.53, against 0.30 for the Mapillary sidewalk class alone). The frames come from the same video as the training frames, so this is not an independent test. A second video is needed.
- Footpath and obstacles: 3 to 11 footpath seconds per segment on one video. A footpath fully covered by parked vehicles is detected as no footpath, so blocking may be higher than shown. Usable share depends on the reach setting (3 patches). Vendor stalls are sometimes labelled as vehicles. Furniture and animal counts are not checked by eye.
- Trees: canopy and green view disagree (rho -0.03, n=9). Modelled shade covers buildings and trees and uses the same canopy file as the canopy column. Tree shade from green view failed on 7 hand-checked frames.
- Maintenance: no result. The segmentation surface classes fired on coloured objects and missed real damage.
- Segments shorter than 30 m are not rated in air, cars, trees, footpath and obstacles.
- Only one daytime video has been run. The night video is untested.

## Data and privacy

Videos, pictures of people and model files are not in the repo. The tables hold one row per tracked person: box statistics and an inferred label. They hold no images and no names. Results are reported in aggregate only. Street lines come from OpenStreetMap (c) OpenStreetMap contributors (ODbL). The heat model SOLWEIG is under GPL-3.0.

## Next steps

1. Final routes from the next rounds, then the same steps for each video.
2. GPS logger app for new rides, so anchors can be built automatically.
3. Decide whether heat enters as a predictor of women's presence or as a risk output.
4. Flood: test the stream rule, compare HAND and dips with the Chennai zones over the whole city, fix class breaks so cities share one scale. Then a hot-season reference day for heat and a measure for evening and night.
5. A labelled validation sample to report error rates.
6. Trees: decide which measure leads for a walking woman, and retry tree shade on the footpath with the actual videos.
7. Footpath and obstacles: test on a second video.
8. Maintenance: hand-label garbage, broken slabs and litter, then count by segment.
9. Label about 10 fresh bikes to test the 0.3 rider rule.
10. Air: a street-level method for the actual route, and an automatic parked or occupied classifier.

## Questions for review

1. Is a three-way movement label, with the unsure group reviewed by eye, a sound approach?
2. What is the best way to validate visually inferred gender when only aggregates are reported?
3. Is placing people on streets with a few landmark anchors good enough for a prototype, or should we wait for GPS?
4. Should heat be a predictor of women's presence, or the hazard in a risk output?