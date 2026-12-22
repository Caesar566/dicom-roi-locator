from __future__ import annotations

import argparse
import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import nrrd
import numpy as np
import pydicom
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

LOG = logging.getLogger(__name__)
DEFAULT_EXCEL = "测试集1至4_类别修改与三切面复核.xlsx"
POSITIONS = r"_(?:LAP|LLAT|LMED|RAP|RLAT|RMED)$"


def path_parts(value: str) -> tuple[str, ...]:
    return tuple(p for p in re.split(r"[\\/]+", value) if p and p != ".")


def sequence_id(value: str) -> str:
    value = re.sub(r"\.dcm$", "", value, flags=re.I)
    value = re.sub(r"_ORI$", "", value, flags=re.I)
    return re.sub(POSITIONS, "", value, flags=re.I).casefold()


@dataclass(frozen=True)
class Record:
    row: int
    review_row: int
    test_set: str
    original_cell: str
    patient: str
    position: str
    filename: str
    original_path: str
    center: tuple[int, int, int]
    image_count: int

    @property
    def sequence(self) -> str:
        return sequence_id(path_parts(self.original_path)[-2])


@dataclass(frozen=True)
class Entry:
    parts: tuple[str, ...]
    actual: Path | None


def tree_files(path: Path) -> list[tuple[str, ...]]:
    """Read Unicode `tree` output; directories need not have trailing slashes."""
    stack: list[str] = []
    files = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"^([│ ]*)(?:├── |└── )(.*)$", line)
        if not match:
            continue
        depth = len(match[1]) // 4
        stack = stack[:depth]
        stack.append(match[2])
        if match[2].lower().endswith(".dcm") or match[2].lower().endswith("_dcm.nrrd"):
            files.append(tuple(stack))
    return files


class FileIndex:
    def __init__(self, roots: Iterable[Path], tree: Path | None):
        self.entries: dict[str, list[Entry]] = defaultdict(list)
        seen: set[Path] = set()
        self.roots = list(roots)
        for root in self.roots:
            if not root.is_dir():
                raise ValueError(f"数据根目录不存在：{root}")
            for folder, directories, files in os.walk(root):
                directories[:] = [d for d in directories if d not in {".venv", ".git", "__pycache__"}]
                for name in files:
                    if not (name.lower().endswith(".dcm") or name.lower().endswith("_dcm.nrrd")):
                        continue
                    actual = (Path(folder) / name).resolve()
                    if actual not in seen:
                        self.entries[name.casefold()].append(Entry(actual.parts, actual))
                        seen.add(actual)
        if tree and tree.is_file():
            for parts in tree_files(tree):
                self.entries[parts[-1].casefold()].append(Entry(parts, None))

    def crops(self, record: Record) -> list[Entry]:
        entries = []
        for e in self.entries.get(record.filename.casefold(), []):
            parts = [p.casefold() for p in e.parts]
            if record.patient.casefold() in parts and sequence_id(e.parts[-2]) == record.sequence:
                entries.append(e)
            elif e.actual and e.actual.parent in self.roots:
                # A loose sample is only considered when its sibling DICOM has the
                # exact sequence identity. Never reuse a loose 0_dcm.nrrd globally.
                siblings = e.actual.parent.glob("*.dcm")
                if any(sequence_id(p.name) == record.sequence for p in siblings):
                    entries.append(e)
        original = Path(record.original_path)
        if original.is_file() and not any(e.actual == original.resolve() for e in entries):
            entries.insert(0, Entry(original.resolve().parts, original.resolve()))
        return entries

    def dicoms(self, record: Record) -> list[Entry]:
        entries = []
        for name, group in self.entries.items():
            if not name.endswith(".dcm"):
                continue
            for e in group:
                # Series UID is globally identifying. For non-UID names also
                # require the patient folder, to avoid repeated sequence numbers.
                identity = sequence_id(e.parts[-1]) == record.sequence or sequence_id(e.parts[-2]) == record.sequence
                patient_ok = record.patient.casefold() in {p.casefold() for p in e.parts}
                uid_ok = bool(re.fullmatch(r"\d+(?:\.\d+)+", record.sequence))
                if identity and (patient_ok or uid_ok):
                    entries.append(e)
        return entries


def read_records(workbook) -> list[Record]:
    paths = workbook["路径清单"]
    review = workbook["影像复核"]
    review_keys: dict[tuple[str, ...], int] = {}
    for row in range(1, review.max_row + 1):
        value = review.cell(row, 3).value
        if isinstance(value, str) and value.endswith("_dcm.nrrd"):
            label = re.sub(r"\s+", "", str(review.cell(row, 2).value))
            key = (label, *path_parts(value))
            if key in review_keys:
                raise ValueError(f"影像复核存在重复记录：{key}")
            review_keys[key] = row
    image_rows = Counter()
    for image in review._images:
        anchor = image.anchor
        if hasattr(anchor, "_from") and anchor._from.col == 6:
            image_rows[anchor._from.row + 1] += 1
    records = []
    for row in range(1, paths.max_row + 1):
        filename = paths.cell(row, 6).value
        if not isinstance(filename, str) or not filename.endswith("_dcm.nrrd"):
            continue
        get = lambda col: str(paths.cell(row, col).value or "")
        label = re.sub(r"\s+", "", get(2) + get(3))
        # G is a concatenation formula in this workbook. Use its source columns
        # instead of requiring Excel to evaluate or cache the formula.
        key = (label, get(4), get(5), get(6))
        if key not in review_keys:
            raise ValueError(f"路径清单第 {row} 行找不到对应的轴位图记录")
        values = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*", get(14))
        if not values or len(path_parts(get(16))) < 2:
            raise ValueError(f"路径清单第 {row} 行中心坐标或完整影像路径无效")
        review_row = review_keys[key]
        records.append(Record(row, review_row, get(2), get(3), get(4), get(5), filename,
                              get(16), tuple(map(int, values.groups())), image_rows[review_row]))
    if not records:
        raise ValueError("路径清单中没有可定位记录")
    if len(records) != len(review_keys):
        raise ValueError("轴位图记录与路径清单数量不一致，请先核对工作表")
    return records


@lru_cache(maxsize=1)
def load_dicom(path: Path) -> tuple[np.ndarray, bytes]:
    ds = pydicom.dcmread(path)
    if int(ds.get("SamplesPerPixel", 1)) != 1:
        raise ValueError("当前仅支持单通道灰度 DICOM；彩色数据需单独处理")
    data = ds.pixel_array
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3 or data.dtype.kind not in "iu":
        raise ValueError(f"不支持的 DICOM 像素维度或类型：{data.shape}, {data.dtype}")
    data = np.ascontiguousarray(data)
    return data, data.tobytes()


def exact_offsets(source: np.ndarray, crop: np.ndarray, center: tuple[int, int, int],
                  raw: bytes | None = None, max_hits: int = 10000) -> list[tuple[int, int, int]]:
    """Return all fully verified XYZ translations. Both arrays are ordered ZYX.

    This deliberately ignores NRRD spacing/origin: these exports can reset the
    origin or change spacing without changing the underlying voxel samples.
    """
    if source.ndim != 3 or crop.ndim != 3:
        raise ValueError("影像必须是三维灰度体积")
    cz, cy, cx = crop.shape
    sz, sy, sx = source.shape
    x, y, z = center
    if not (0 <= x < cx and 0 <= y < cy and 0 <= z < cz):
        raise ValueError(f"中心坐标 {center} 超出裁剪影像尺寸 XYZ={(cx, cy, cz)}")
    if any(c > s for c, s in zip(crop.shape, source.shape)):
        return []
    if source.dtype.kind not in "iu" or crop.dtype.kind not in "iu":
        raise ValueError("精确字节匹配仅支持整数灰度数据")
    bounds = np.iinfo(source.dtype)
    if crop.min() < bounds.min or crop.max() > bounds.max:
        return []
    crop = np.ascontiguousarray(crop, dtype=source.dtype)
    # Choose a textured full row, avoiding repetitive black borders.
    planes = sorted({0, z, cz // 2, cz - 1})
    candidates = [(float(crop[k, j].std()), k, j)
                  for k in planes for j in range(cy)]
    deviation, az, ay = max(candidates)
    if deviation == 0:
        raise ValueError("缺少有纹理的像素行，不能可靠地进行精确定位")
    needle = crop[az, ay].tobytes()
    haystack = source.tobytes() if raw is None else raw
    itemsize = source.dtype.itemsize
    offsets = []
    start = 0
    hits = 0
    while True:
        hit = haystack.find(needle, start)
        if hit < 0:
            break
        start = hit + 1
        hits += 1
        if hits > max_hits:
            raise ValueError("像素行重复过多，已停止；不能确定是否已找到全部候选")
        if hit % itemsize:
            continue
        pixel = hit // itemsize
        ox = pixel % sx
        oy = (pixel // sx) % sy - ay
        oz = pixel // (sx * sy) - az
        if not (0 <= ox <= sx - cx and 0 <= oy <= sy - cy and 0 <= oz <= sz - cz):
            continue
        # Reject accidental row matches cheaply, then verify every voxel.
        if not all(np.array_equal(source[oz + k, oy:oy + cy, ox:ox + cx], crop[k])
                   for k in sorted({0, z, cz - 1})):
            continue
        if all(np.array_equal(source[oz + k, oy:oy + cy, ox:ox + cx], crop[k])
               for k in range(cz)):
            offsets.append((ox, oy, oz))
    return offsets


def describe(entries: list[Entry]) -> str:
    return "\n".join(dict.fromkeys(str(e.actual) if e.actual else "/".join(e.parts) for e in entries))


def locate(record: Record, index: FileIndex) -> list[dict]:
    base = {"所属测试集": record.test_set, "原单元格": record.original_cell,
            "影像复核行": record.review_row, "路径清单行": record.row,
            "轴位图片": f"G{record.review_row}", "患者文件夹": record.patient,
            "体位": record.position, "影像文件名": record.filename,
            "原类别": None, "最终类别": None,
            "局部中心XYZ(0起)": ", ".join(map(str, record.center)),
            "定位状态": "", "候选序号": None, "DICOM路径": "", "NRRD路径": "",
            "DICOM帧号(1起)": None, "帧索引z(0起)": None, "横坐标x(0起)": None,
            "纵坐标y(0起)": None, "偏移XYZ": "", "核验体素数": None, "说明": ""}
    if record.image_count != 1:
        return [base | {"定位状态": "图片信息待核对",
                        "说明": f"该行轴位列含 {record.image_count} 张图片，不能将同一中心套用到多张图片"}]
    crop_entries = index.crops(record)
    dcm_entries = index.dicoms(record)
    crops = sorted({e.actual for e in crop_entries if e.actual})
    dcms = sorted({e.actual for e in dcm_entries if e.actual})
    if not crops or not dcms:
        missing = []
        if not crops:
            missing.append("缺少可读取的裁剪NRRD" + ("（tree.md中有记录）" if crop_entries else ""))
        if not dcms:
            missing.append("缺少可读取的原始DICOM" + ("（tree.md中有记录）" if dcm_entries else ""))
        return [base | {"定位状态": "文件缺失", "NRRD路径": describe(crop_entries),
                        "DICOM路径": describe(dcm_entries), "说明": "；".join(missing)}]
    results = []
    errors = []
    for crop_path in crops:
        try:
            crop, _ = nrrd.read(str(crop_path), index_order="C")
        except Exception as exc:
            errors.append(f"{crop_path}: {exc}")
            continue
        for dcm_path in dcms:
            try:
                source, raw = load_dicom(dcm_path)
                offsets = exact_offsets(source, crop, record.center, raw)
                for dx, dy, dz in offsets:
                    x, y, z = (a + b for a, b in zip(record.center, (dx, dy, dz)))
                    results.append(base | {"定位状态": "精确匹配", "候选序号": len(results) + 1,
                                           "DICOM路径": str(dcm_path), "NRRD路径": str(crop_path),
                                           "DICOM帧号(1起)": z + 1, "帧索引z(0起)": z,
                                           "横坐标x(0起)": x, "纵坐标y(0起)": y,
                                           "偏移XYZ": f"{dx}, {dy}, {dz}", "核验体素数": int(crop.size),
                                           "说明": "整个裁剪体积逐体素相同；坐标为截图十字中心"})
            except Exception as exc:
                LOG.warning("%s: %s", dcm_path, exc)
                errors.append(f"{crop_path} -> {dcm_path}: {exc}")
    if results:
        if len(results) > 1:
            for result in results:
                result["定位状态"] = "多个精确候选"
        if errors:
            for result in results:
                result["说明"] += "；部分文件失败，候选可能不完整：" + "；".join(errors)
        return results
    return [base | {"定位状态": "读取或匹配失败" if errors else "无精确匹配",
                    "NRRD路径": describe(crop_entries), "DICOM路径": describe(dcm_entries),
                    "说明": "；".join(errors) if errors else
                    "未找到完整一致的裁剪区域；可能经过重采样、翻转或灰度变换，需另做图像配准"}]


def style_sheet(sheet) -> None:
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="305496")
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for column in sheet.iter_cols():
        width = max(len(str(c.value or "")) for c in column)
        sheet.column_dimensions[column[0].column_letter].width = min(55, max(14, width + 2))


def validate_new_output(output: Path) -> None:
    """Reject every existing directory entry, including dangling symlinks."""
    if os.path.lexists(output):
        raise FileExistsError(f"输出路径已存在，禁止覆盖：{output}；请指定新的 --output 文件名")
    if output.suffix.lower() != ".xlsx":
        raise ValueError("输出文件扩展名必须是 .xlsx")
    if not output.parent.is_dir():
        raise ValueError(f"输出目录不存在：{output.parent}；请指定已有目录")
    if output.parent.resolve() != Path.cwd().resolve():
        raise ValueError(f"结果文件只能保存在当前运行目录：{Path.cwd()}；--output 请只填写新文件名")


def save_new_workbook(workbook, output: Path) -> None:
    """Only create a new output; never open an existing file for writing.

    The exclusive open is essential: an existence check alone cannot prevent
    another process from creating the destination while matching is running.
    Do not remove a partially written output if saving fails.
    """
    validate_new_output(output)
    with output.open("xb") as stream:
        workbook.save(stream)


def run(excel: Path, output: Path, roots: list[Path], tree: Path | None,
        rows: set[int] | None = None) -> Counter:
    if excel.resolve() == output.resolve():
        raise ValueError("输出文件必须与原始表格不同")
    # Fail before opening/processing source data when the destination is taken.
    validate_new_output(output)
    workbook = load_workbook(excel)
    records = read_records(workbook)
    if rows is not None:
        known_rows = {r.row for r in records}
        if rows - known_rows:
            raise ValueError(f"以下行不是路径清单数据行：{sorted(rows - known_rows)}")
        records = [r for r in records if r.row in rows]
    index = FileIndex(roots, tree)
    # openpyxl automatically chooses a fresh sheet name on name collisions.
    # Preserve any result sheets already present in the input workbook.
    details = workbook.create_sheet("轴位定位结果")
    review = workbook["影像复核"]
    headers = ["定位状态", "DICOM帧号(1起)", "原图中心XYZ(0起)", "候选数量", "定位说明"]
    for col, header in enumerate(headers, 10):
        review.cell(7, col, header)
        review.cell(7, col).font = Font(bold=True)
        review.column_dimensions[get_column_letter(col)].width = 28 if col < 14 else 55
    counts = Counter()
    for i, record in enumerate(records, 1):
        LOG.info("[%d/%d] 第%d行 %s %s %s", i, len(records), record.row,
                 record.test_set, record.original_cell, record.patient)
        results = locate(record, index)
        for result in results:
            result["原类别"] = workbook["路径清单"].cell(record.row, 8).value
            result["最终类别"] = workbook["路径清单"].cell(record.row, 10).value
        if i == 1:
            details.append(list(results[0]))
        for result in results:
            details.append(list(result.values()))
            details.cell(details.max_row, 5).hyperlink = f"#'影像复核'!G{record.review_row}"
            details.cell(details.max_row, 5).style = "Hyperlink"
        matches = [r for r in results if r["DICOM帧号(1起)"] is not None]
        status = results[0]["定位状态"]
        counts[status] += 1
        summary = [status, "\n".join(str(r["DICOM帧号(1起)"]) for r in matches),
                   "\n".join(f'{r["横坐标x(0起)"]}, {r["纵坐标y(0起)"]}, {r["帧索引z(0起)"]}'
                             for r in matches), len(matches), results[0]["说明"]]
        for col, value in enumerate(summary, 10):
            review.cell(record.review_row, col, value)
            review.cell(record.review_row, col).alignment = Alignment(vertical="top", wrap_text=True)
        LOG.info("  %s%s", status, f'，帧号 {summary[1]}' if matches else "")
    style_sheet(details)
    notes = workbook.create_sheet("定位说明")
    for line in [
        ["项目", "说明"],
        ["定位对象", "轴位图黄色十字中心；取路径清单的中心坐标 I,J,K，不是病灶包围框"],
        ["坐标约定", "x=列，y=行，z=帧索引，均从0开始；DICOM帧号=z+1；数组索引为 volume[z,y,x]"],
        ["算法", "通过有纹理的像素行精确字节搜索平移候选，再验证整个裁剪体积的每个体素"],
        ["空间信息", "不使用导出NRRD中可能重置的原点和间距推断偏移；不输出患者空间毫米坐标"],
        ["缺失文件", "tree.md只记录目录，不能代替真实影像文件；缺失项不填写猜测坐标"],
        ["适用范围", "整数灰度影像直接裁剪；重采样、翻转、旋转、灰度变换会导致无精确匹配"],
        ["多个候选", "所有通过完整体积核验的位置均单独列出；不自动选择某一个"],
        ["执行范围", f'路径清单行：{sorted(rows)}' if rows is not None else "路径清单全部记录"],
        ["真实数据目录", "\n".join(map(str, roots))],
        ["统计", "；".join(f"{key}：{value}" for key, value in counts.items())],
    ]:
        notes.append(line)
    style_sheet(notes)
    save_new_workbook(workbook, output)
    load_dicom.cache_clear()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="将Excel轴位图十字中心精确映射到原始DICOM，并生成新Excel")
    parser.add_argument("--excel", type=Path, default=Path(DEFAULT_EXCEL), help="输入Excel")
    parser.add_argument("--root", type=Path, action="append", help="真实影像根目录，可重复指定；默认当前目录")
    parser.add_argument("--tree", type=Path, default=Path("tree.md"), help="可选目录清单，默认tree.md")
    parser.add_argument("--output", type=Path, help="仅在当前目录创建新文件，已存在则报错；默认：原文件名_轴位定位.xlsx")
    parser.add_argument("--rows", type=int, nargs="+", help="仅处理路径清单中指定的Excel行号，例如 --rows 24")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    output = args.output or Path.cwd() / (args.excel.stem + "_轴位定位.xlsx")
    try:
        counts = run(args.excel, output, [p.resolve() for p in (args.root or [Path.cwd()])],
                     args.tree, set(args.rows) if args.rows else None)
    except Exception as exc:
        parser.exit(1, f"错误：{exc}\n")
    LOG.info("已保存：%s\n%s", output.resolve(), "；".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
