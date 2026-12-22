"""Excel 轴位图中心到原始 DICOM 的精确定位。"""


def main() -> None:
    from .locator import main as run

    run()
