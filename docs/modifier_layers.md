# Modifier layers (street elements)

All modifier layers are read from the street video, one value per street segment. Scripts are in `code/5_modifiers/` (shade scripts in `code/4_hazards/heat/`). Pilot: video5, Nanganallur, 13 segments, filmed 22 Nov 2026. Segments with less than 30 m filmed are marked too short.

## Segmentation model
- Mapillary Vistas Mask2Former (Swin-Large, 66 classes), run on every second of the video. It was chosen after a first test with SegFormer-b0 Cityscapes.
- DINOv2-small patch features (14 px patches) feed a small footpath classifier learned from 15 hand-marked frames (clicked polygons, `footpath_labels.json`).

## Cars
- Bikes and 4-wheelers (cars, trucks, buses) as separate columns per 100 m.
- Parked bikes: two columns, an automatic "no rider seen" upper bound and a hand-corrected pilot count. Occupied rule: rider geometry >= 0.3.
- Source: the air vehicle tracking (`code/4_hazards/air/`).

## Footpath
- Three measures wanted: present or absent, usable share, width in metres. Built so far: presence and share (`7_footpath_trees_by_segment.py`) and usable share (`12_usable_footpath.py`).
- Usable share = footpath patches divided by footpath patches plus vehicle patches touching the footpath (reach 3 patches). Any vehicle counts, parked or moving.
- Width in metres is not built yet.

## Obstacles
- `13_footpath_obstacles.py`: poles, lights and signs, street furniture (bins, benches, boxes, hydrants), stray animals and slow carts, as separate columns beside vehicles. People are not counted.
- Parked vehicles come from the Cars parked-bike columns. A building-line rule was tested (`14_frontage_vehicles.py`) and dropped, because it flagged almost every vehicle.
- `15_obstacles_table.py` joins everything into `route_obstacles_table.csv`.

## Trees
- Canopy: share of street pixels with satellite canopy (`nanganallur_canopy.tif`).
- Green view: vegetation share of the full frame.
- Tree shade on the footpath from green view (`9_tree_shade_footpath.py`): tested, failed on 7 hand-checked frames.
- Modelled shade: SOLWEIG midday shadow hours per segment (`11_solweig_shadow.py`, `12_segment_shade.py`). It covers buildings and trees, and it uses the same canopy file as the canopy column.
- `11_trees_table.py` joins the four measures into `route_trees.csv`.

## Maintenance (planned)
- First test: potholes, standing water, manholes from the segmentation model (`16_surface_condition.py`). It fired on coloured objects on the road and missed real damage, so it is not used.
- Next: hand labels for garbage, broken slabs and litter.

## Known limits
- One video, 3 to 11 footpath seconds per segment, nothing validated.
- Canopy and green view disagree (rho -0.03, n=9).
- A footpath fully covered by parked vehicles reads as no footpath.
- Vendor stalls are sometimes labelled as vehicles.
- Footpath model tested on 9 held-out frames of one video (IoU 0.53 against 0.30 for the stock model).

## Next
- Test the footpath model on a second video.
- Retry tree shade on the footpath with the actual videos.
- Hand-label about 10 fresh bikes to check the 0.3 rider rule.
- Build footpath width.