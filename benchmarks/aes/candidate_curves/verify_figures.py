"""Verify the published figures against case IDs and channels; render a review sheet with Python."""

import argparse
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

from atlas import BASE, ORDER, PLATES, read


def preview(page, width):
    pix = page.get_pixmap(matrix=fitz.Matrix(width / page.rect.width, width / page.rect.width), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--work", type=Path, default=Path("build/candidate-curves/preview"))
    args = p.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    book = fitz.open(args.base / "atlas.pdf")
    assert len(book) == len(ORDER) + 1
    assert len(book.get_toc()) == len(ORDER)
    assert sorted(link["page"] for link in book[0].get_links()) == list(range(1, len(book)))
    thumbnails = []
    normalize = lambda s: "".join(s.replace("−", "-").split()).lower()
    for index, k in enumerate(ORDER, 1):
        m, data = read(args.base, k)
        page = book[index]
        individual = fitz.open(args.base / "curves" / (k + ".pdf"))
        assert len(individual) == 1
        with Image.open(args.base / "models" / (PLATES[k] + ".png")) as im:
            assert im.mode == "RGB" and im.size == (2040, 744)
            for cell in np.array_split(np.asarray(im)[145:550], 3, axis=1):
                assert np.mean(np.min(cell, axis=-1) < 210) > 0.028
            target = im.crop((0, 88, im.width, im.height)).resize((320, 103), Image.Resampling.LANCZOS)
        panels = [info for info in page.get_image_info() if info["bbox"][3] < 0.49 * page.rect.height]
        assert len(panels) == 1, f"{k} missing or duplicated model plate"
        rect = fitz.Rect(panels[0]["bbox"])
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect, alpha=False)
        actual = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(
            target.size, Image.Resampling.LANCZOS
        )
        discrepancy = np.mean(np.abs(np.asarray(target, dtype=float) - np.asarray(actual, dtype=float)))
        if discrepancy > 1.75:
            raise ValueError(f"{k}: published model differs from its source plate ({discrepancy:.2f})")
        for frame in (page, individual[0]):
            txt = normalize(frame.get_text())
            for label in [m["x_label"], m["y_label"], m["reference_name"], *m["methods"]]:
                if normalize(label) not in txt:
                    raise ValueError(f"{k}: missing {label} in PDF")
            for word in frame.get_text("words"):
                if not (
                    0 <= word[0] < word[2] <= frame.rect.width + 1
                    and 0 <= word[1] < word[3] <= frame.rect.height + 1
                ):
                    raise ValueError(f"{k}: out-of-page text {word[:5]}")
        assert k in page.get_text()
        thumbnails.append(preview(page, 245))
        if k in ("L01", "M01", "F01", "B02", "M03", "M06", "P06", "P14"):
            preview(page, 960).save(args.work / (k + ".png"))
        individual.close()
    sheet = Image.new("RGB", (5 * 255, 5 * 320), (227, 231, 232))
    for i, thumb in enumerate(thumbnails):
        sheet.paste(thumb, (i % 5 * 255 + 5, i // 5 * 320 + 5))
    sheet.save(args.work / "all-pages.jpg", quality=90)
    print(f"Checked {len(ORDER)} Blender plates, {len(ORDER)} response PDFs and {len(book)} atlas pages.")


if __name__ == "__main__":
    main()
