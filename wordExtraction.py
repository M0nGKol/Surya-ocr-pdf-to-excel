import pdfplumber

PDF_PATH = "data/ឃ្លាំង RBK A1.docx1 - Copy.pdf"

with pdfplumber.open(PDF_PATH) as pdf:
    page = pdf.pages[0]   # start with page 1 only
    words = page.extract_words(
        use_text_flow=True,
        keep_blank_chars=True
    )

for w in words[:40]:
    print(w["text"])
