import pdfplumber
import pandas as pd
import re
import os

def clean_currency(value):
    if not value: return 0.0
    # Remove $, commas, and non-numeric chars except decimal point
    clean_val = re.sub(r'[^\d.]', '', str(value))
    return float(clean_val) if clean_val else 0.0

def extract_supplier_rbk(file_path):
    data = []
    try:
        with pdfplumber.open(file_path) as pdf:
            print(f"Processing {len(pdf.pages)} pages from RBK PDF...")
            for i, page in enumerate(pdf.pages):
                try:
                    table = page.extract_table()
                    if table:
                        for row in table[1:]: # Skip header
                            if row and len(row) >= 5:
                                data.append({
                                    'item_name': row[1], # Column: កូដនឹងឈ្មោះទំនិញ
                                    'qty_in_case': re.findall(r'\d+', str(row[2]))[0] if re.findall(r'\d+', str(row[2])) else 1,
                                    'bulk_price': clean_currency(row[3]),
                                    'supplier': 'RBK'
                                })
                except Exception as e:
                    print(f"Warning: Error processing page {i+1}: {e}")
                    continue
    except Exception as e:
        print(f"Error opening PDF: {e}")
        raise
    df = pd.DataFrame(data)
    if len(df) > 0:
        df['unit_price'] = df['bulk_price'] / df['qty_in_case'].astype(float)
    return df

def extract_supplier_n(file_path):
    data = []
    try:
        with pdfplumber.open(file_path) as pdf:
            print(f"Processing {len(pdf.pages)} pages from Supplier N PDF...")
            for i, page in enumerate(pdf.pages):
                try:
                    table = page.extract_table()
                    if table:
                        for row in table[1:]:
                            if row and len(row) >= 3:
                                data.append({
                                    'item_name': row[1], # Column: ឈ្មោះទំនិញ
                                    'unit_price_raw': clean_currency(row[2]),
                                    'supplier': 'Supplier_N'
                                })
                except Exception as e:
                    print(f"Warning: Error processing page {i+1}: {e}")
                    continue
    except Exception as e:
        print(f"Error opening PDF: {e}")
        raise
    return pd.DataFrame(data)

# Run extraction
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    print("Extracting RBK data...")
    df_rbk = extract_supplier_rbk(os.path.join(data_dir, "ឃ្លាំង RBK A1.docx1 - Copy.pdf"))
    print("Extracting Supplier N data...")
    df_n = extract_supplier_n(os.path.join(data_dir, "តារាតម្លៃថ្មី (N)_01.26.pdf"))
except Exception as e:
    print(f"Error during extraction: {e}")
    import traceback
    traceback.print_exc()
    raise

# Display results
print("=" * 60)
print("RBK Supplier Data:")
print("=" * 60)
print(f"Total rows: {len(df_rbk)}")
print("\nFirst 10 rows:")
print(df_rbk.head(10).to_string())
print("\n" + "=" * 60)
print("Supplier N Data:")
print("=" * 60)
print(f"Total rows: {len(df_n)}")
print("\nFirst 10 rows:")
print(df_n.head(10).to_string())