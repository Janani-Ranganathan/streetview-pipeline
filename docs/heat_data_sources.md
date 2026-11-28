# Heat layer: data sources (Nanganallur box)

Box (WGS84): west 80.175, south 12.965, east 80.205, north 12.995.
Output grid: UTM 44N (EPSG:32644), 1 m pixels, 3328 x 3264 pixels.
The data files live outside the repo in "5. Data/1. heat data".

## Buildings: nanganallur_buildings_2023.tif
- Source: Google Open Buildings 2.5D Temporal Dataset, snapshot 2023-06-30.
- Tiles: see docs/heat_tile_urls.txt (two tiles, joined along their shared edge).
- Bands: building_fractional_count, building_height, building_presence (float32).
- Native pixels are 0.5 m. Google states the effective detail is about 4 m.
  We read the window at 1 m with nearest-neighbour resampling.
- How it was made: the tile list came from Google's download notebook run in Colab
  (the notebook's own AI patched two lines for newer library versions).
  The cut-out was done with rasterio (merge with bounds and 1 m resolution).
- Heights are not validated for India by the data provider. Planned check:
  compare modelled shade with shade seen in the video frames.

## Trees: nanganallur_canopy.tif
- Source: Meta and WRI High Resolution Canopy Height Map v1, tile 123312212,
  s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/123312212.tif
- Native: EPSG:3857, about 1.19 m pixels, uint8 (metres of height).
- Reprojected with nearest-neighbour onto the building grid above.
- Source imagery was taken at different dates, so this is not a 2023 snapshot.

## Checks done (28 Nov 2026)
- QGIS on the satellite map: building shapes line up with roofs, lanes show as gaps.
  Water bodies show no buildings. Trees: large green areas match, small speckles in
  dense blocks need ground truth from video frames.
- Overlap script (code/4_hazards/heat/2_check_canopy_overlap.py), cut-offs: building
  presence >= 0.5, tree >= 3 m. 18.6% of tree pixels sit on building pixels, against
  33.3% expected if trees ignored buildings. 4.2% are more than 3 m inside a building.

## Weather
- Open-Meteo Historical Weather API (ERA5 based), saved by 1_fetch_weather.py.
- To cite: Zippenfenig (2023) Open-Meteo.com Weather API; Hersbach et al. (2023) ERA5.

## Heat model run (SOLWEIG)
- Model: SOLWEIG (GPL-3.0 licence, so a public repo needs a licence note before release),
  hourly Tmrt and UTCI maps for 22 Nov 2026 over the whole box.
- Settings: utc_offset 5.5 (India), conifer=True. Inputs are the building and canopy
  grids above plus hourly Open-Meteo air temperature, humidity, wind and radiation.
- Hour stamps in the output are the END of each hour. Stamps 18 and 19 have 0 W/m2
  radiation (sunset in Chennai is about 17:40 in late November), so only daylight is used.
- Time windows (stamps): morning 7 to 10 (6 to 10 am), midday 11 to 15 (10 am to 3 pm),
  afternoon 16 and 17 (3 to 5 pm). No evening or night window: without sun the model
  gives almost the same value for every street.
- UTCI bands: 26 to 32 moderate, 32 to 38 strong, 38 to 46 very strong heat stress.
- Scripts in code/4_hazards/heat: 1_fetch_weather, 2_check_canopy_overlap,
  3_solweig_test, 4_check_test, 5_solweig_run, 6_streets, 7_segment_heat,
  8_gps_window, 9_route_heat, 10_route_canopy.

## Streets and heat per segment
- Street lines: OpenStreetMap (osmnx), cut at intersections: 3,626 segments in the box.
  Credit: (c) OpenStreetMap contributors, ODbL.
- Heat is computed for every segment in the box (5 m buffer, street pixels only, buildings
  removed), as mean and 95th percentile per window. The route of a video is cut out
  afterwards, so any later route inside the box reuses the same table.
- Box-wide results (22 Nov): morning mean 32.4 C (spread 1.4), midday 36.1 C (1.0),
  afternoon 29.6 C (0.7). The change between morning and midday (3.7 C) is bigger than the
  differences between streets.
- Route of a video: length-weighted mean of its segments. The 95th percentile cannot be
  averaged exactly, so the highest segment value is reported.

## Video 5 route (pilot)
- Clip about 13:04 to 13:05 Chennai time (confirmed with the person filming), so it falls
  in the midday window. WhatsApp times on the files are the sender's clock (Barcelona,
  4.5 h behind), not filming times.
- Route of 13 segments on Nanganallur 4th Main Road and 6th Main Road, 844 m. The last
  segment is only partly filmed (about 40 m of 189.5 m) and is cut to that length.
- Route heat at midday: mean 35.9 C, highest 95th percentile 39.3 C.
- Canopy check: along the route, model heat falls by about 2 C from 0% to 72% canopy share
  on the street, in the expected direction.

## Known limits
- One day only (22 Nov, a mild time of year). A hot-season reference day (April) is planned.
- Building heights are not validated for India. Water bodies have no buildings and act like
  hot ground in the model.
- Canopy imagery has mixed dates. In the video, one large tree at the start of the route is
  not in the canopy layer.
- GPS: the Google Timeline export has points every 2 to 5 minutes, too sparse for a street
  route. The route was rebuilt from landmarks in the video frames plus these GPS points.
  A GPS logger app with one point per second is planned for the next videos.
- Heat as a predictor of women's presence, or as a risk output: to be decided (30 Nov 2026).