# AOI Rule Transformer

**English** | [简体中文](README.zh-CN.md)

AOI Rule Transformer is a Windows desktop and Python command-line tool for converting customer-provided point, line, or polygon AOIs into procurement-ready polygons for commercial satellite imagery ordering.

Version **3.2.2** uses a constrained minimum-redundancy covering algorithm. It does not simply buffer the source geometry, and it does not claim a mathematical global optimum. Every delivered polygon is validated after it is written to disk. Touching, edge-sharing, or overlapping polygon parts are a mandatory connected group and are optimized into one output polygon; the optional distance-based merge still requires a real procurement-area saving. The desktop interface fixes the safe daily defaults—automatic compute scheduling, balanced search, economic nearby merging, and geometry repair—so users only choose business rules and output options. Shapefile output names may safely contain additional dots, such as `result_3.2.shp`.

## Core constraints

The default 5 km / 25 km² preset enforces all of the following:

1. The output completely covers the original point, line, or polygon geometry.
2. Every exterior edge is at least 5 km long.
3. The minimum caliper width is at least 5 km.
4. Every independent output polygon is at least 25 km².
5. No interior angle is smaller than 60 degrees.
6. Every output has at least four effective vertices; triangles are forbidden.
7. Outputs contain no holes or self-intersections.
8. Among feasible candidates, the algorithm selects the one with the smallest procurement area.

A 5 m coverage guard is enabled by default to prevent projection and file round-trip errors from leaving numerical slivers uncovered. This is **not** a 5 km buffer.

## Built-in presets

| Preset | Minimum edge | Minimum width | Minimum area |
|---|---:|---:|---:|
| Standard 5 km | 5 km | 5 km | 25 km² |
| Standard 3 km | 3 km | 3 km | 25 km² |
| Area only | Not constrained | Not constrained | 300 km² |
| Extended | 5 km | 5 km | 50 km² |
| Extended | 8 km | 8 km | 100 km² |

All thresholds, the minimum angle, coverage guard, and merge distance can also be configured manually. The desktop app uses balanced search by default; advanced search profiles remain available through the command line. Enter `0` for minimum edge or minimum width to disable that specific constraint.

## Supported formats

Inputs:

- Point, line, or polygon Shapefile
- Point, line, or polygon GeoJSON
- Point, line, or polygon KML

Outputs:

- Polygon Shapefile
- Polygon GeoJSON

Point and line inputs are automatically converted to covering polygons. Touching, edge-sharing, or overlapping polygon parts are always collapsed by transitive connected component into one output polygon, even when optional nearby merging is disabled. Separate parts within the configured distance are merged only when the result reduces total procurement area.

## Download and run

Download the Windows executable:

- [矢量范围规则修改工具3.2.2.exe](release/矢量范围规则修改工具3.2.2.exe)
- [SHA-256 checksum](release/SHA256.txt)

No Python installation is required for the packaged executable.

1. Select an input vector file.
2. Choose a preset or enter custom thresholds.
3. Select a new output file, or choose overwrite mode with automatic backup.
4. Click **Start Processing**.

The prominent progress bar reports reading, per-part optimization, economic merging, writing, strict validation, global coverage validation, and report generation. It reaches 100% only after all post-write checks pass.

Selected checkboxes use the native Windows checkmark indicator.

`MC_*` audit fields are enabled by default. CSV/JSON/PNG report generation is available but disabled by default because the written vector is always strictly validated even when report files are not requested.

## Output reports and fields

When report generation is enabled, the tool writes:

- `*_质检报告.csv`: per-polygon validation table
- `*_质检报告.json`: complete constraints, coverage, timing, and methods
- `*_覆盖效果.png`: overall source/output overlay
- `*_覆盖效果_分面.png`: per-output detail panels

Optional `MC_*` Shapefile fields include:

| Field | Meaning |
|---|---|
| `MC_AREA` | Output area in km² |
| `MC_ADDED` | Added procurement area in km² |
| `MC_EDGE` | Minimum exterior edge in km |
| `MC_WIDTH` | Minimum caliper width in km |
| `MC_ANGLE` | Minimum interior angle in degrees |
| `MC_VERT` | Vertex count |
| `MC_SRCS` | Source part identifiers |
| `MC_METHOD` | Selected candidate method |

## Command line

Install dependencies and run from source:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_vector_tool.py
```

Headless examples:

```powershell
.\.venv\Scripts\python.exe .\run_vector_tool.py --headless `
  --input input.shp --output output.shp `
  --preset 5km-25km2 --progress

.\.venv\Scripts\python.exe .\run_vector_tool.py --headless `
  --input input.kml --output output.shp `
  --preset 300km2 --progress
```

## Validation

The v3.2.2 release passed 49 automated tests, including:

- point KML to polygon conversion;
- line GeoJSON to polygon conversion;
- complete post-write spatial coverage;
- 5 km / 25 km² and 3 km / 25 km² constraints;
- a 300 km² area-only rule with no hidden edge or width constraint;
- no triangles, holes, or self-intersections;
- automatic backup when overwriting a Shapefile;
- progress completion only after successful validation.
- mandatory transitive fusion of adjacent polygon parts even when optional nearby merging is disabled;
- preservation of separate outputs when polygons are not adjacent and optional nearby merging is disabled.
- packaged one-file execution avoids the PyInstaller process-pool deadlock path while preserving the deterministic candidate search.
- Shapefile output names with additional dots preserve the complete `.shp/.shx/.dbf/.prj/.cpg` sidecar set.

Representative business geometries produced zero uncovered area in all three primary presets. See [Algorithm details](BACKEND_ALGORITHM.md) for the exact validation logic.

The v3.2 adjacency rule was also validated on five dense business Shapefiles with the custom 5 km edge, 5 km width, and 300 km² minimum-area settings. All outputs had zero uncovered area and passed edge, width, area, angle, vertex, hole, and self-intersection checks. The v3.1 performance comparison remains available as historical acceleration evidence; actual timing varies with CPU load and storage. See the [performance comparison](docs/PERFORMANCE_v3.1.0.zh-CN.md).

## Repository layout

```text
src/vector_rule_tool/          GUI, CLI, vector I/O, and processing APIs
scripts/procurement_aoi_min_cover.py
                               constrained geometry search implementation
tests/                         automated tests
release/                       packaged Windows executable and checksum
build.ps1                      reproducible PyInstaller build
```

## Build the executable

The release was built and tested on Windows 11 with Python 3.14.5.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

The build runs the test suite, packages a single-file executable, launches the packaged binary in self-test mode, and then writes the release checksums.

## Optimization scope

The feasible-polygon search is deterministic and strictly validates its result, but constrained minimum-area polygon construction is a non-convex combinatorial optimization problem. The project therefore does not claim a proven global optimum. A deeper search expands the candidate set without relaxing any hard constraint.
