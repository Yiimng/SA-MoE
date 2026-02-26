# demo_crop_pdf_to_match.py
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

# -------- 可选：生成两个示例 PDF，用来验证效果 --------
def make_demo_pdfs(ref_path="ref.pdf", src_path="src.pdf"):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    # 参考 PDF：A4
    c = canvas.Canvas(ref_path, pagesize=A4)
    c.setFont("Helvetica", 18)
    c.drawString(50, A4[1] - 70, "REF (A4)")
    c.rect(40, 40, A4[0] - 80, A4[1] - 120)
    c.showPage()
    c.save()

    # 待裁剪 PDF：更大页面
    c = canvas.Canvas(src_path, pagesize=(700, 1000))
    c.setFont("Helvetica", 18)
    c.drawString(50, 950, "SRC (700x1000) - will be cropped to A4")
    c.rect(20, 20, 660, 960)
    c.showPage()
    c.save()


# -------- 核心：将 src_pdf 裁剪到与 ref_pdf 相同的长宽 --------
def _display_size_from_page(page):
    """
    返回 (显示宽, 显示高, rotate角度, 原始宽, 原始高)
    注意：如果页面有 /Rotate=90/270，显示宽高会与原始宽高对调。
    """
    raw_w = float(page.mediabox.width)
    raw_h = float(page.mediabox.height)
    rotate = int(page.get("/Rotate") or 0) % 360
    if rotate in (90, 270):
        return raw_h, raw_w, rotate, raw_w, raw_h
    return raw_w, raw_h, rotate, raw_w, raw_h


def crop_pdf_to_match(
    ref_pdf: str,
    src_pdf: str,
    out_pdf: str,
    anchor: str = "center",
    pad_if_smaller: bool = False,
):
    """
    ref_pdf: 参考PDF（取第1页作为目标尺寸）
    src_pdf: 要裁剪的PDF
    out_pdf: 输出PDF
    anchor: 裁剪锚点：center / topleft / topright / bottomleft / bottomright
    pad_if_smaller: 如果 src 某页比目标尺寸还小：
        False -> 保持原样不裁
        True  -> 用空白页“补齐”，把原页居中贴上去（不会放大内容）
    """
    ref_reader = PdfReader(ref_pdf)
    target_w, target_h, _, _, _ = _display_size_from_page(ref_reader.pages[0])

    src_reader = PdfReader(src_pdf)
    writer = PdfWriter()

    for page in src_reader.pages:
        raw_w = float(page.mediabox.width)
        raw_h = float(page.mediabox.height)
        rotate = int(page.get("/Rotate") or 0) % 360

        # 如果该页有 90/270 旋转，想要“显示尺寸”匹配，就需要在原始坐标系里对调目标宽高
        desired_raw_w, desired_raw_h = (target_w, target_h) if rotate in (0, 180) else (target_h, target_w)

        # 能裁剪（src页比目标大）
        if raw_w >= desired_raw_w and raw_h >= desired_raw_h:
            if anchor == "center":
                left = (raw_w - desired_raw_w) / 2
                bottom = (raw_h - desired_raw_h) / 2
            elif anchor == "topleft":
                left = 0
                bottom = raw_h - desired_raw_h
            elif anchor == "topright":
                left = raw_w - desired_raw_w
                bottom = raw_h - desired_raw_h
            elif anchor == "bottomleft":
                left = 0
                bottom = 0
            elif anchor == "bottomright":
                left = raw_w - desired_raw_w
                bottom = 0
            else:
                raise ValueError(f"Unknown anchor: {anchor}")

            right = left + desired_raw_w
            top = bottom + desired_raw_h

            rect = RectangleObject((left, bottom, right, top))
            # 同时改 mediabox/cropbox/trimbox 等，兼容更多查看器/打印流程
            page.mediabox = rect
            page.cropbox = rect
            page.trimbox = rect
            page.bleedbox = rect
            page.artbox = rect

            writer.add_page(page)

        # 不能裁剪（src页比目标小）
        else:
            if not pad_if_smaller:
                writer.add_page(page)  # 保持原样
            else:
                new_page = writer.add_blank_page(width=desired_raw_w, height=desired_raw_h)
                tx = (desired_raw_w - raw_w) / 2
                ty = (desired_raw_h - raw_h) / 2
                new_page.merge_translated_page(page, tx, ty, expand=False)

    with open(out_pdf, "wb") as f:
        writer.write(f)


if __name__ == "__main__":
    # 1) 生成示例文件（你有自己的pdf就把这行注释掉）
    make_demo_pdfs("ref.pdf", "src.pdf")

    # 2) 将 src.pdf 裁剪到与 ref.pdf 相同长宽
    crop_pdf_to_match(
        ref_pdf="ref.pdf",
        src_pdf="src.pdf",
        out_pdf="src_cropped.pdf",
        anchor="center",        # 居中裁剪
        pad_if_smaller=False,   # 小于目标尺寸时不补齐
    )

    print("Done -> src_cropped.pdf")
