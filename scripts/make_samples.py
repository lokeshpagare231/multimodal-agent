import os

import fitz
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "samples")
os.makedirs(OUT, exist_ok=True)


def write_pdf(path, pages):
    doc = fitz.open()
    for body in pages:
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(56, 56, 540, 760), body, fontsize=12, fontname="helv", lineheight=1.4
        )
    doc.save(path)
    doc.close()


def meeting_notes():
    pages = [
        "Quarterly Planning Meeting — Notes\nDate: 2026-05-12\n\n"
        "Attendees: Priya (PM), Marco (Eng Lead), Sara (Design), Devin (QA).\n\n"
        "Agenda:\n1. Review of last quarter\n2. Roadmap for v2\n3. Hiring\n4. Open issues",
        "Discussion\n\n"
        "The team agreed that onboarding drop-off is the biggest problem this quarter. "
        "Marco reported that the checkout service latency improved by 30% after the caching work. "
        "Sara presented two redesign directions; the group preferred the minimal variant. "
        "Devin raised concerns about flaky tests in the payments suite. "
        "Budget for a new backend hire was tentatively approved pending finance sign-off.",
        "Action Items\n\n"
        "- Priya to finalize the v2 roadmap document by Friday.\n"
        "- Marco to migrate the checkout service to the new cache by end of month.\n"
        "- Sara to deliver high-fidelity mockups of the minimal onboarding flow next week.\n"
        "- Devin to stabilize the flaky payment tests before the next release.\n"
        "- Priya to follow up with finance on the backend hire approval.\n\n"
        "Next meeting: 2026-05-26.",
    ]
    write_pdf(os.path.join(OUT, "meeting_notes.pdf"), pages)


def pdf_with_youtube_url():
    pages = [
        "Research Brief — Transformer Models\n\n"
        "This brief collects background material for the study group. The core lecture we will "
        "discuss is available online and everyone should review it before the session.\n\n"
        "Primary source video: https://www.youtube.com/watch?v=dQw4w9WgXcQ\n\n"
        "Please watch the video and come prepared with questions about attention mechanisms "
        "and positional encoding. Supplementary reading will be shared separately.",
    ]
    write_pdf(os.path.join(OUT, "pdf_with_youtube_url.pdf"), pages)


def code_screenshot():
    code = (
        "def find_duplicates(items):\n"
        "    dupes = []\n"
        "    for i in range(len(items)):\n"
        "        for j in range(len(items)):\n"
        "            if i != j and items[i] == items[j]:\n"
        "                dupes.append(items[i])\n"
        "    return dupes\n"
        "\n"
        "print(find_duplicates([1, 2, 2, 3, 3, 3]))\n"
    )
    width, height = 760, 320
    img = Image.new("RGB", (width, height), "#f7f7f7")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((24, 20), code, fill="#1a1a1a", font=font)
    img.save(os.path.join(OUT, "code_screenshot.png"))


if __name__ == "__main__":
    meeting_notes()
    pdf_with_youtube_url()
    code_screenshot()
    print("pdf/image samples written to", OUT)
