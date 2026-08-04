from __future__ import annotations

import json
import os
import shutil
import tempfile
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime
from pathlib import Path
from typing import Any

import shapefile
from pyproj import CRS
from shapely import force_2d
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    mapping,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from .models import FieldSpec, VectorDataset, VectorFeature


SUPPORTED_SUFFIXES = {".shp", ".geojson", ".json", ".kml"}
SHAPEFILE_SIDECARS = (
    ".shp",
    ".shx",
    ".dbf",
    ".prj",
    ".cpg",
    ".sbn",
    ".sbx",
    ".qix",
    ".fix",
    ".shp.xml",
)


class VectorIOError(RuntimeError):
    pass


def read_vector(path: str | Path) -> VectorDataset:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise VectorIOError(f"找不到输入文件: {source}")
    suffix = source.suffix.lower()
    if suffix == ".shp":
        return _read_shapefile(source)
    if suffix in {".geojson", ".json"}:
        return _read_geojson(source)
    if suffix == ".kml":
        return _read_kml(source)
    raise VectorIOError(
        "仅支持 Shapefile (.shp)、GeoJSON (.geojson/.json) 和 KML (.kml)"
    )


def _read_shapefile(path: Path) -> VectorDataset:
    required = [path, path.with_suffix(".shx"), path.with_suffix(".dbf")]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise VectorIOError(f"Shapefile 缺少必需文件: {', '.join(missing)}")
    prj_path = path.with_suffix(".prj")
    if not prj_path.exists():
        raise VectorIOError("输入 Shapefile 缺少 .prj 坐标系文件，无法安全按 km/km² 计算")

    cpg_path = path.with_suffix(".cpg")
    cpg_value = cpg_path.read_text(encoding="ascii", errors="ignore").strip() if cpg_path.exists() else ""
    candidates = _encoding_candidates(cpg_value)
    reader = None
    records = None
    selected_encoding = candidates[0]
    last_error: Exception | None = None
    for encoding in candidates:
        try:
            trial = shapefile.Reader(str(path), encoding=encoding)
            trial_records = trial.records()
            reader = trial
            records = trial_records
            selected_encoding = encoding
            break
        except Exception as exc:
            last_error = exc
            try:
                trial.close()
            except Exception:
                pass
    if reader is None or records is None:
        raise VectorIOError(f"DBF 文本编码无法识别: {last_error}")

    crs_text = prj_path.read_text(encoding="utf-8-sig", errors="strict").strip()
    try:
        crs = CRS.from_wkt(crs_text)
    except Exception as exc:
        raise VectorIOError(f".prj 坐标系无法解析: {exc}") from exc

    polygon_types = {
        shapefile.POLYGON,
        shapefile.POLYGONM,
        shapefile.POLYGONZ,
    }
    point_types = {
        shapefile.POINT,
        shapefile.POINTM,
        shapefile.POINTZ,
        shapefile.MULTIPOINT,
        shapefile.MULTIPOINTM,
        shapefile.MULTIPOINTZ,
    }
    line_types = {
        shapefile.POLYLINE,
        shapefile.POLYLINEM,
        shapefile.POLYLINEZ,
    }
    if reader.shapeType not in polygon_types | point_types | line_types:
        raise VectorIOError(
            f"输入必须是面、线或点矢量，当前类型为 {reader.shapeTypeName}"
        )
    geometry_kind = (
        "polygon"
        if reader.shapeType in polygon_types
        else "point"
        if reader.shapeType in point_types
        else "line"
    )

    try:
        fields = [
            FieldSpec(f.name, f.field_type, f.size, f.decimal)
            for f in reader.fields
            if f.name != "DeletionFlag"
        ]
        features: list[VectorFeature] = []
        for index, (shp, record) in enumerate(zip(reader.shapes(), records), start=1):
            if shp.shapeType == shapefile.NULL:
                raise VectorIOError(f"第 {index} 个要素几何为空")
            try:
                geometry = force_2d(shape(shp.__geo_interface__))
            except Exception as exc:
                raise VectorIOError(f"第 {index} 个要素几何无法读取: {exc}") from exc
            features.append(VectorFeature(geometry, record.as_dict(), index))
    finally:
        reader.close()

    if not features:
        raise VectorIOError("输入矢量中没有要素")
    return VectorDataset(path, "shapefile", crs, crs_text, features, fields, selected_encoding, geometry_kind)


def _read_geojson(path: Path) -> VectorDataset:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise VectorIOError(f"GeoJSON 读取失败: {exc}") from exc
    if data.get("type") != "FeatureCollection":
        raise VectorIOError("GeoJSON 必须是 FeatureCollection")

    crs = CRS.from_epsg(4326)
    crs_text = crs.to_wkt()
    crs_obj = data.get("crs")
    if isinstance(crs_obj, dict):
        name = crs_obj.get("properties", {}).get("name")
        if name:
            try:
                crs = CRS.from_user_input(name)
                crs_text = crs.to_wkt()
            except Exception as exc:
                raise VectorIOError(f"GeoJSON CRS 无法解析: {name}") from exc

    raw_features = data.get("features") or []
    raw_geometries: list[BaseGeometry] = []
    raw_properties: list[dict[str, Any]] = []
    for index, item in enumerate(raw_features, start=1):
        geom_obj = item.get("geometry")
        if geom_obj is None:
            raise VectorIOError(f"第 {index} 个要素几何为空")
        geometry = force_2d(shape(geom_obj))
        raw_geometries.append(geometry)
        raw_properties.append(dict(item.get("properties") or {}))
    if not raw_geometries:
        raise VectorIOError("输入 GeoJSON 中没有要素")
    normalized_properties, fields = _normalize_external_properties(raw_properties)
    features = [
        VectorFeature(geometry, normalized_properties[index], index + 1)
        for index, geometry in enumerate(raw_geometries)
    ]
    geometry_kind = _geometry_kind(features)
    return VectorDataset(path, "geojson", crs, crs_text, features, fields, "utf-8", geometry_kind)


def _read_kml(path: Path) -> VectorDataset:
    try:
        root = ET.parse(path).getroot()
    except Exception as exc:
        raise VectorIOError(f"KML 读取失败: {exc}") from exc

    raw_items: list[tuple[BaseGeometry, dict[str, Any]]] = []
    for placemark in root.findall(".//{*}Placemark"):
        points: list[Point] = []
        lines: list[LineString] = []
        for coordinate_node in placemark.findall(".//{*}Point/{*}coordinates"):
            text = (coordinate_node.text or "").strip()
            if not text:
                continue
            first = text.split()[0]
            parts = first.split(",")
            if len(parts) < 2:
                continue
            try:
                points.append(Point(float(parts[0]), float(parts[1])))
            except ValueError:
                continue
        for coordinate_node in placemark.findall(
            ".//{*}LineString/{*}coordinates"
        ):
            coordinates: list[tuple[float, float]] = []
            for token in (coordinate_node.text or "").strip().split():
                parts = token.split(",")
                if len(parts) < 2:
                    continue
                try:
                    coordinates.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
            if len(coordinates) >= 2:
                lines.append(LineString(coordinates))
        if not points and not lines:
            continue
        if points and lines:
            raise VectorIOError("同一 KML Placemark 不能混合 Point 和 LineString")
        properties: dict[str, Any] = {
            "KML_NAME": _child_text(placemark, "name"),
            "KML_DESC": _child_text(placemark, "description"),
        }
        for data_node in placemark.findall(".//{*}ExtendedData/{*}Data"):
            key = data_node.attrib.get("name") or "field"
            value_node = data_node.find("{*}value")
            properties[key] = (value_node.text or "") if value_node is not None else ""
        for data_node in placemark.findall(".//{*}ExtendedData/{*}SchemaData/{*}SimpleData"):
            key = data_node.attrib.get("name") or "field"
            properties[key] = data_node.text or ""
        geometry = (
            points[0]
            if len(points) == 1
            else MultiPoint(points)
            if points
            else lines[0]
            if len(lines) == 1
            else MultiLineString(lines)
        )
        raw_items.append((geometry, properties))

    if not raw_items:
        raise VectorIOError("KML 中没有可读取的 Point 或 LineString 要素")
    normalized_properties, fields = _normalize_external_properties([item[1] for item in raw_items])
    features = [
        VectorFeature(force_2d(item[0]), normalized_properties[index], index + 1)
        for index, item in enumerate(raw_items)
    ]
    crs = CRS.from_epsg(4326)
    geometry_kind = _geometry_kind(features)
    return VectorDataset(
        path,
        "kml",
        crs,
        crs.to_wkt(),
        features,
        fields,
        "utf-8",
        geometry_kind,
    )


def _geometry_kind(features: list[VectorFeature]) -> str:
    kinds: set[str] = set()
    for feature in features:
        if isinstance(feature.geometry, (Polygon, MultiPolygon)):
            kinds.add("polygon")
        elif isinstance(feature.geometry, (Point, MultiPoint)):
            kinds.add("point")
        elif isinstance(feature.geometry, (LineString, MultiLineString)):
            kinds.add("line")
        else:
            raise VectorIOError(f"不支持的几何类型: {feature.geometry.geom_type}")
    if len(kinds) != 1:
        raise VectorIOError("不支持点、线、面混合的同一输入文件")
    return next(iter(kinds))


def _child_text(parent: ET.Element, local_name: str) -> str:
    node = parent.find(f"{{*}}{local_name}")
    return (node.text or "").strip() if node is not None else ""


def _normalize_external_properties(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[FieldSpec]]:
    source_names: list[str] = []
    for item in items:
        for key in item:
            if key not in source_names:
                source_names.append(key)
    used: set[str] = set()
    mapping_names: dict[str, str] = {}
    for position, source_name in enumerate(source_names, start=1):
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", source_name).strip("_").upper()[:10]
        if not cleaned:
            cleaned = f"FIELD_{position}"
        candidate = cleaned
        counter = 2
        while candidate in used:
            suffix = str(counter)
            candidate = f"{cleaned[:10-len(suffix)]}{suffix}"
            counter += 1
        used.add(candidate)
        mapping_names[source_name] = candidate
    normalized = [
        {mapping_names[key]: value for key, value in item.items()}
        for item in items
    ]
    fields: list[FieldSpec] = []
    for source_name in source_names:
        field_name = mapping_names[source_name]
        values = [item.get(source_name) for item in items if item.get(source_name) not in (None, "")]
        if values and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            fields.append(FieldSpec(field_name, "N", 18, 6))
        else:
            max_length = max((len(str(v).encode("utf-8")) for v in values), default=20)
            fields.append(FieldSpec(field_name, "C", min(254, max(20, max_length)), 0))
    return normalized, fields

def write_vector(dataset: VectorDataset, output_path: str | Path) -> tuple[Path, Path | None]:
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".shp":
        return _write_shapefile_transaction(dataset, target)
    if target.suffix.lower() in {".geojson", ".json"}:
        return _write_geojson_transaction(dataset, target)
    raise VectorIOError("输出仅支持 .shp 或 .geojson")


def _write_shapefile_transaction(dataset: VectorDataset, target: Path) -> tuple[Path, Path | None]:
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{target.stem}_tmp_", dir=target.parent))
    temp_target = temp_dir / target.name
    backup_dir: Path | None = None
    existing = [p for p in _sidecar_paths(target) if p.exists()]
    try:
        writer = shapefile.Writer(str(temp_target), shapeType=shapefile.POLYGON, encoding="utf-8")
        writer.autoBalance = 1
        for field in dataset.fields:
            writer.field(field.name[:10], field.field_type, size=field.size, decimal=field.decimal)
        field_names = [f.name for f in dataset.fields]
        for feature in dataset.features:
            geometry = _orient_for_shapefile(feature.geometry)
            writer.shape(mapping(geometry))
            writer.record(*(feature.properties.get(name) for name in field_names))
        writer.close()
        _shapefile_sidecar(temp_target, ".prj").write_text(
            dataset.crs_text,
            encoding="utf-8",
        )
        _shapefile_sidecar(temp_target, ".cpg").write_text(
            "UTF-8",
            encoding="ascii",
        )

        check = shapefile.Reader(str(temp_target), encoding="utf-8")
        try:
            if len(check) != len(dataset.features):
                raise VectorIOError("写入后的要素数量校验失败")
            if any(s.shapeType == shapefile.NULL for s in check.shapes()):
                raise VectorIOError("写入后发现空几何")
        finally:
            check.close()

        if existing:
            backup_dir = _create_backup_dir(target)
            for original in existing:
                shutil.copy2(original, backup_dir / original.name)

        staged = [p for p in _sidecar_paths(temp_target) if p.exists()]
        placed: list[Path] = []
        try:
            for staged_file in staged:
                destination = _target_for_staged(staged_file, temp_target, target)
                os.replace(staged_file, destination)
                placed.append(destination)
            staged_suffixes = {_logical_suffix(p, temp_target) for p in staged}
            for stale in _sidecar_paths(target):
                if stale.exists() and _logical_suffix(stale, target) not in staged_suffixes:
                    stale.unlink()
        except Exception:
            _rollback_files(placed, target, backup_dir)
            raise
        return target, backup_dir
    except VectorIOError:
        raise
    except Exception as exc:
        raise VectorIOError(f"Shapefile 写入失败: {exc}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _write_geojson_transaction(dataset: VectorDataset, target: Path) -> tuple[Path, Path | None]:
    backup: Path | None = None
    if target.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = target.with_name(f"{target.stem}_backup_{stamp}{target.suffix}")
        counter = 2
        while backup.exists():
            backup = target.with_name(f"{target.stem}_backup_{stamp}_{counter}{target.suffix}")
            counter += 1
        shutil.copy2(target, backup)

    content: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": mapping(feature.geometry),
                "properties": _json_safe(feature.properties),
            }
            for feature in dataset.features
        ],
    }
    authority = dataset.crs.to_authority()
    if authority and authority != ("EPSG", "4326"):
        content["crs"] = {
            "type": "name",
            "properties": {"name": f"{authority[0]}:{authority[1]}"},
        }
    temp = target.with_name(f".{target.name}.tmp")
    try:
        temp.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        parsed = json.loads(temp.read_text(encoding="utf-8"))
        if len(parsed.get("features", [])) != len(dataset.features):
            raise VectorIOError("GeoJSON 写入后校验失败")
        os.replace(temp, target)
        return target, backup
    except Exception as exc:
        if temp.exists():
            temp.unlink()
        raise VectorIOError(f"GeoJSON 写入失败: {exc}") from exc


def _encoding_candidates(cpg_value: str) -> list[str]:
    normalized = cpg_value.strip().strip('"').upper()
    mapping_table = {
        "65001": "utf-8",
        "UTF8": "utf-8",
        "UTF-8": "utf-8",
        "936": "gb18030",
        "GBK": "gb18030",
        "GB2312": "gb18030",
        "ANSI 936": "gb18030",
    }
    first = mapping_table.get(normalized, cpg_value.strip() or "utf-8")
    result: list[str] = []
    for item in (first, "utf-8", "gb18030", "cp936"):
        if item and item.lower() not in {x.lower() for x in result}:
            result.append(item)
    return result


def _orient_for_shapefile(geometry: Any) -> Polygon | MultiPolygon:
    if isinstance(geometry, Polygon):
        return orient(geometry, sign=-1.0)
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon([orient(part, sign=-1.0) for part in geometry.geoms])
    raise VectorIOError(f"输出几何不是面: {geometry.geom_type}")


def _shapefile_sidecar(shp_path: Path, suffix: str) -> Path:
    """Return a sidecar path without treating dots in the stem as suffixes."""

    return shp_path.with_name(shp_path.stem + suffix)


def _sidecar_paths(shp_path: Path) -> list[Path]:
    return [
        _shapefile_sidecar(shp_path, suffix)
        for suffix in SHAPEFILE_SIDECARS
    ]


def _logical_suffix(path: Path, shp_path: Path) -> str:
    base_name = shp_path.stem
    return path.name[len(base_name) :].lower()


def _target_for_staged(staged: Path, staged_shp: Path, target_shp: Path) -> Path:
    suffix = _logical_suffix(staged, staged_shp)
    return _shapefile_sidecar(target_shp, suffix)


def _create_backup_dir(target: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = target.parent / f"{target.stem}_backup_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = target.parent / f"{target.stem}_backup_{stamp}_{counter}"
        counter += 1
    candidate.mkdir(parents=False)
    return candidate


def _rollback_files(placed: list[Path], target: Path, backup_dir: Path | None) -> None:
    for path in placed:
        if path.exists():
            path.unlink()
    if backup_dir is not None:
        for backup_file in backup_dir.iterdir():
            shutil.copy2(backup_file, target.parent / backup_file.name)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
