import tempfile
import unittest
import os
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import Workbook, load_workbook

from seg_fix.locator import (FileIndex, Record, exact_offsets, read_records, run,
                             save_new_workbook, sequence_id, tree_files, validate_new_output)


class ExactMatchTests(unittest.TestCase):
    def setUp(self):
        self.source = np.random.default_rng(42).integers(0, 256, (15, 24, 48), dtype=np.uint8)
        self.crop = self.source[4:10, 5:17, 13:33].copy()
        self.center = (10, 6, 3)

    def test_translation_and_center(self):
        self.assertEqual(exact_offsets(self.source, self.crop, self.center), [(13, 5, 4)])

    def test_multiple_occurrences(self):
        self.source[4:10, 5:17, 0:20] = self.crop
        self.source[4:10, 5:17, 24:44] = self.crop
        self.assertEqual(exact_offsets(self.source, self.crop, self.center), [(0, 5, 4), (24, 5, 4)])

    def test_full_volume_verified_not_just_anchor_row(self):
        # Change a voxel away from the first, center and last verification planes.
        self.crop[1, 0, 0] ^= 1
        self.assertEqual(exact_offsets(self.source, self.crop, self.center), [])

    def test_right_and_bottom_boundaries(self):
        crop = self.source[-3:, -8:, -16:].copy()
        self.assertEqual(exact_offsets(self.source, crop, (15, 7, 2)), [(32, 16, 12)])

    def test_non_uint8_and_dtype_conversion(self):
        source = self.source.astype(np.uint16) * 4
        crop = source[4:10, 5:17, 13:33].astype(np.int32)
        self.assertEqual(exact_offsets(source, crop, self.center), [(13, 5, 4)])

    def test_uint16_byte_order(self):
        source = self.source.astype(">u2") * 2
        crop = source[4:10, 5:17, 13:33].copy()
        self.assertEqual(exact_offsets(source, crop, self.center), [(13, 5, 4)])

    def test_out_of_range_pixels_do_not_wrap(self):
        crop = self.crop.astype(np.uint16) + 256
        self.assertEqual(exact_offsets(self.source, crop, self.center), [])

    def test_invalid_center(self):
        with self.assertRaisesRegex(ValueError, "超出"):
            exact_offsets(self.source, self.crop, (20, 6, 3))

    def test_untextured_data_is_explicit_failure(self):
        with self.assertRaisesRegex(ValueError, "纹理"):
            exact_offsets(self.source, np.zeros_like(self.crop), self.center)


class FileResolutionTests(unittest.TestCase):
    def record(self, sequence="2.25.123_RAP", patient="patient"):
        return Record(24, 24, "测试集3", "V8", patient, "RAP", "0_dcm.nrrd",
                      f"F:\\old\\patch\\{patient}\\{sequence}\\0_dcm.nrrd", (2, 3, 1), 1)

    def test_tree_preserves_nested_and_sibling_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tree.md"
            path.write_text(".\n├── patch\n│   ├── p1\n│   │   └── s1\n│   │       └── 0_dcm.nrrd\n"
                            "│   └── p2\n│       └── s2\n│           └── 1_dcm.nrrd\n"
                            "└── raw\n    └── 2.25.123_ORI.dcm\n", encoding="utf-8")
            self.assertEqual(tree_files(path), [("patch", "p1", "s1", "0_dcm.nrrd"),
                                                ("patch", "p2", "s2", "1_dcm.nrrd"),
                                                ("raw", "2.25.123_ORI.dcm")])

    def test_loose_sample_requires_matching_uid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "0_dcm.nrrd").touch()
            (root / "2.25.123_ORI.dcm").touch()
            index = FileIndex([root], None)
            self.assertEqual(len(index.crops(self.record())), 1)
            self.assertEqual(len(index.crops(self.record("2.25.999_RAP"))), 0)

    def test_relocated_patch_requires_patient_and_sequence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for patient, sequence in [("patient", "2.25.123_RAP"),
                                      ("other_patient", "2.25.123_RAP"),
                                      ("patient", "2.25.999_RAP")]:
                p = root / "patch" / patient / sequence / "0_dcm.nrrd"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            index = FileIndex([root], None)
            self.assertEqual(len(index.crops(self.record())), 1)

    def test_non_uid_dicom_requires_patient(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for patient in ["patient", "other_patient"]:
                p = root / patient / "62_92551_LAP" / "62_92551.dcm"
                p.parent.mkdir(parents=True)
                p.touch()
            index = FileIndex([root], None)
            entries = index.dicoms(self.record("62_92551_LAP"))
            self.assertEqual(len(entries), 1)
            self.assertIn("patient", entries[0].parts)

    def test_sequence_normalization(self):
        self.assertEqual(sequence_id("2.25.123_RAP"), sequence_id("2.25.123_ORI.dcm"))
        self.assertEqual(sequence_id("62_92551_LAP"), sequence_id("62_92551.dcm"))

    def test_read_records_does_not_depend_on_formula_cache(self):
        w = Workbook()
        review = w.create_sheet("影像复核")
        paths = w.create_sheet("路径清单")
        review.cell(24, 2, "测试集3\nV8")
        review.cell(24, 3, "patient\\RAP\\0_dcm.nrrd")
        for col, value in {2: "测试集3", 3: "V8", 4: "patient", 5: "RAP", 6: "0_dcm.nrrd",
                           7: '=D24&"\\"&E24&"\\"&F24', 14: "254, 105, 82",
                           16: "F:\\old\\patient\\2.25.123_RAP\\0_dcm.nrrd"}.items():
            paths.cell(24, col, value)
        records = read_records(w)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].review_row, 24)
        self.assertEqual(records[0].center, (254, 105, 82))


class OutputSafetyTests(unittest.TestCase):
    def test_new_output_can_be_read(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "new.xlsx"
            workbook = Workbook()
            workbook.active["A1"] = "new result"
            save_new_workbook(workbook, path)
            self.assertEqual(load_workbook(path).active["A1"].value, "new result")

    def test_existing_file_is_unchanged_and_writer_not_called(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "protected.xlsx"
            path.write_bytes(b"original bytes")
            workbook = Mock()
            with self.assertRaises(FileExistsError):
                save_new_workbook(workbook, path)
            self.assertEqual(path.read_bytes(), b"original bytes")
            workbook.save.assert_not_called()

    def test_existing_directory_is_not_changed(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "protected.xlsx"
            path.mkdir()
            with self.assertRaises(FileExistsError):
                save_new_workbook(Mock(), path)
            self.assertTrue(path.is_dir())

    def test_symlinks_are_rejected_even_when_target_is_missing(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            root = Path(folder)
            target = root / "target.xlsx"
            target.write_bytes(b"original bytes")
            for name, destination in [("link.xlsx", target), ("broken.xlsx", root / "missing.xlsx")]:
                link = root / name
                try:
                    link.symlink_to(destination)
                except (OSError, NotImplementedError):
                    self.skipTest("symlinks unavailable")
                with self.assertRaises(FileExistsError):
                    save_new_workbook(Mock(), link)
                self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_bytes(), b"original bytes")
            self.assertFalse((root / "missing.xlsx").exists())

    def test_hardlink_cannot_overwrite_source(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            original = Path(folder) / "original.xlsx"
            original.write_bytes(b"original bytes")
            alias = Path(folder) / "alias.xlsx"
            os.link(original, alias)
            with self.assertRaises(FileExistsError):
                save_new_workbook(Mock(), alias)
            self.assertEqual(original.read_bytes(), b"original bytes")
            self.assertEqual(alias.read_bytes(), b"original bytes")

    def test_file_created_after_check_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "raced.xlsx"
            workbook = Mock()

            def concurrent_create(output):
                # Simulate another process creating a file after the preflight
                # check, before this process opens the output stream.
                output.write_bytes(b"other process data")

            with patch("seg_fix.locator.validate_new_output", side_effect=concurrent_create):
                with self.assertRaises(FileExistsError):
                    save_new_workbook(workbook, path)
            self.assertEqual(path.read_bytes(), b"other process data")
            workbook.save.assert_not_called()

    def test_existing_output_fails_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "existing.xlsx"
            path.write_bytes(b"do not touch")
            with patch("seg_fix.locator.load_workbook") as load:
                with self.assertRaises(FileExistsError):
                    run(Path(folder) / "input.xlsx", path, [Path(folder)], None)
                load.assert_not_called()
            self.assertEqual(path.read_bytes(), b"do not touch")

    def test_input_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            path = Path(folder) / "input.xlsx"
            path.write_bytes(b"input bytes")
            with self.assertRaisesRegex(ValueError, "原始表格不同"):
                run(path, path, [Path(folder)], None)
            self.assertEqual(path.read_bytes(), b"input bytes")

    def test_missing_parent_is_not_created(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            output = Path(folder) / "missing" / "result.xlsx"
            with self.assertRaisesRegex(ValueError, "输出目录不存在"):
                save_new_workbook(Mock(), output)
            self.assertFalse(output.parent.exists())

    def test_non_xlsx_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            output = Path(folder) / "new.dcm"
            with self.assertRaisesRegex(ValueError, "扩展名"):
                validate_new_output(output)
            self.assertFalse(output.exists())

    def test_output_outside_current_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            other = Path(folder) / "data_disk"
            other.mkdir()
            output = other / "new.xlsx"
            with self.assertRaisesRegex(ValueError, "只能保存在当前运行目录"):
                save_new_workbook(Mock(), output)
            self.assertFalse(output.exists())

    def test_symlinked_output_directory_cannot_bypass_restriction(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            root = Path(folder)
            other = root / "data_disk"
            other.mkdir()
            link = root / "link"
            try:
                link.symlink_to(other, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "只能保存在当前运行目录"):
                save_new_workbook(Mock(), link / "new.xlsx")
            self.assertFalse((other / "new.xlsx").exists())


if __name__ == "__main__":
    unittest.main()
