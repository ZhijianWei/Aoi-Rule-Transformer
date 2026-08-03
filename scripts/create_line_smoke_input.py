from __future__ import annotations

import sys
from pathlib import Path

import shapefile
from pyproj import CRS


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: create_line_smoke_input.py OUTPUT.shp")
    output = Path(sys.argv[1]).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with shapefile.Writer(str(output), shapeType=shapefile.POLYLINE) as writer:
        writer.field("NAME", "C", size=40)
        writer.line(
            [
                [
                    (119.7000, 35.5500),
                    (119.7600, 35.5900),
                    (119.8250, 35.5520),
                ]
            ]
        )
        writer.record("line_a")
        writer.line(
            [
                [
                    (119.8350, 35.5600),
                    (119.8750, 35.6100),
                    (119.9200, 35.5850),
                ]
            ]
        )
        writer.record("line_b")
    output.with_suffix(".prj").write_text(
        CRS.from_epsg(4326).to_wkt(version="WKT1_ESRI"),
        encoding="utf-8",
    )
    output.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    print(output)


if __name__ == "__main__":
    main()
