import pdfplumber
import pandas as pd

all_rows = []

with pdfplumber.open("data/ឃ្លាំង RBK A1.docx1 - Copy.pdf") as pdf:
    for page in pdf.pages:
        tables = page.extract_tables()
        for table in tables:
            all_rows.extend(table)

df = pd.DataFrame(all_rows)
df.to_excel("supplier_raw.xlsx", index=False)
