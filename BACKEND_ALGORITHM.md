# Backend Algorithm (v3.2.2)

[简体中文](docs/ALGORITHM.zh-CN.md)

## Source files

- Shared GUI/CLI API: `src/vector_rule_tool/latest_backend.py`
- Computational geometry search: `scripts/procurement_aoi_min_cover.py`
- Vector I/O: `src/vector_rule_tool/vector_io.py`
- Rule and result models: `src/vector_rule_tool/models.py`
- Desktop GUI: `src/vector_rule_tool/gui.py`
- Command line: `src/vector_rule_tool/cli.py`

## Processing pipeline

1. Read SHP, GeoJSON, or KML while preserving point, line, and polygon geometry types.
2. Split supported multipart geometries into processable point, line, or polygon parts.
3. Find exact polygon connected components using overlap/contact predicates. Every transitive touching component is mandatorily grouped, regardless of the optional merge switch, group-size cap, or area-saving test.
4. Transform each resulting work group into a local metric projection so distance and area are measured in metres.
5. Add the configured coverage guard to the source geometry.
6. Generate oriented rectangles, rotated-grid covers, simplified outer boundaries, and regularized-edge seeds.
7. Reduce candidate area through redundant-vertex removal, uniform shrinking, and boundary-directed coordinate search.
8. Revalidate complete coverage and every hard constraint after each accepted modification.
9. Test remaining separate nearby parts for economic merging and accept only a merge that reduces total area by at least 1,000 m².
10. Transform the result back to the source CRS and write it transactionally.
11. Reopen the written file, validate every output polygon, and run a record-order-independent global coverage check.
12. Produce CSV, JSON, and optional PNG reports.

## Feasibility checks

For candidate polygon `P` and required source geometry `S`:

- `P.covers(S)`, with a numerical coverage tolerance of 0.02 m;
- `area(P) >= minimum_area`;
- `min(edge_lengths(P)) >= minimum_edge`, unless the configured limit is zero;
- `minimum_caliper_width(P) >= minimum_width`, unless the configured limit is zero;
- `min(interior_angles(P)) >= minimum_angle`;
- at least four exterior vertices and four effective turns;
- valid simple polygon geometry with no interior rings.

Candidate construction uses a 0.20 m distance margin and a 100 m² area margin to protect against coordinate round trips. When the 300 km² area-only preset is selected, the edge and width design limits remain exactly zero; the safety margin does not create hidden constraints.

## Optimization objective

Candidates are ordered by:

1. satisfaction of every hard constraint;
2. smaller output area;
3. stable geometric tie-breakers such as shorter maximum edge.

A local shrink is accepted only if coverage remains complete and area decreases by at least 1 m². Mandatory adjacency grouping is a hard procurement rule and may increase area compared with independent outputs. The later optional distance-based merge is accepted only if it reduces the combined area by at least 1,000 m².

The implementation performs deterministic constrained candidate search. It does not claim a mathematically proven global optimum for this non-convex combinatorial problem.

## Progress reporting

- 1–5%: input reading, part creation, and mandatory adjacency grouping;
- 5–54%: per-part constrained optimization;
- 55–84%: economic merge search;
- 85–90%: output construction and writing;
- 90–95%: per-feature and global coverage validation;
- 96–100%: reports and preview images.

The GUI displays this value directly in the top progress bar and logs major stages. It reports 100% only after all post-write checks succeed.

## Tests

Run:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
```

The v3.2.2 suite contains 49 tests covering geometry constraints, point/line conversion, vector format round trips, dotted Shapefile output names, backups, progress, the area-only rule, deterministic performance paths, transitive mandatory adjacency fusion, post-normalization overlap regrouping, balanced minimum-area filling, preservation of separate non-adjacent outputs, simplified GUI defaults, and the frozen one-file execution path. Source runs may use independent candidate workers; the packaged EXE keeps the same deterministic search in-process to avoid a PyInstaller process-pool deadlock observed on dense real data.
