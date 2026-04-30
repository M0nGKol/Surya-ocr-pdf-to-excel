import os
import re
import pandas as pd
from pdf2image import convert_from_path
from PIL import Image
import argparse

# Option 1: Using Surya OCR (better for Khmer, but requires GPU)
try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    SURYA_AVAILABLE = True
except ImportError:
    SURYA_AVAILABLE = False
    print("Surya not available. Will use EasyOCR instead.")

# Option 2: Using EasyOCR (fallback, works on CPU)
try:
    import easyocr
    import numpy as np
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

# Configuration
ROW_TOLERANCE = 20
COLUMN_TOLERANCE = 50
DPI = 300  # Higher DPI for better OCR accuracy


def get_row_y(row_items):
    """Helper to get the average Y center of a row."""
    if not row_items:
        return 0
    centers = [(item.bbox[1] + item.bbox[3]) / 2 for item in row_items]
    return sum(centers) / len(centers)


def get_column_x(item):
    """Helper to get the X center of an item."""
    return (item.bbox[0] + item.bbox[2]) / 2


def sort_into_rows(text_lines, tolerance=20):
    """Groups OCR text lines into visual rows based on Y coordinates."""
    sorted_lines = sorted(text_lines, key=lambda line: line.bbox[1])
    rows = []
    
    while sorted_lines:
        current_line = sorted_lines.pop(0)
        current_row_y = (current_line.bbox[1] + current_line.bbox[3]) / 2
        row_items = [current_line]
        remaining_lines = []
        
        for line in sorted_lines:
            line_y = (line.bbox[1] + line.bbox[3]) / 2
            if abs(line_y - current_row_y) < tolerance:
                row_items.append(line)
            else:
                remaining_lines.append(line)
        
        sorted_lines = remaining_lines
        row_items.sort(key=lambda item: item.bbox[0])
        rows.append(row_items)
    
    rows.sort(key=lambda r: get_row_y(r))
    return rows


def detect_columns(rows, column_tolerance=50):
    """Detect column positions by analyzing X-coordinates across all rows."""
    if not rows:
        return []
    
    all_x_positions = []
    for row in rows:
        for item in row:
            all_x_positions.append(get_column_x(item))
    
    if not all_x_positions:
        return []
    
    all_x_positions.sort()
    column_centers = []
    
    for x in all_x_positions:
        found_column = False
        for col_center in column_centers:
            if abs(x - col_center) < column_tolerance:
                found_column = True
                break
        
        if not found_column:
            column_centers.append(x)
    
    column_centers.sort()
    return column_centers


def assign_to_columns(row_items, column_centers, column_tolerance=50):
    """Assign row items to columns based on their X positions."""
    row_data = [''] * len(column_centers)
    
    for item in row_items:
        item_x = get_column_x(item)
        min_dist = float('inf')
        best_col = 0
        
        for idx, col_x in enumerate(column_centers):
            dist = abs(item_x - col_x)
            if dist < min_dist and dist < column_tolerance:
                min_dist = dist
                best_col = idx
        
        if min_dist < column_tolerance:
            if row_data[best_col]:
                row_data[best_col] += ' ' + item.text
            else:
                row_data[best_col] = item.text
    
    return row_data


def extract_table_data_surya(text_lines, row_tolerance=20, column_tolerance=50):
    """Extract structured table data from Surya OCR text lines."""
    rows = sort_into_rows(text_lines, tolerance=row_tolerance)
    
    if not rows:
        return []
    
    column_centers = detect_columns(rows, column_tolerance)
    
    if not column_centers:
        return [[item.text for item in row] for row in rows]
    
    table_data = []
    for row_items in rows:
        row_data = assign_to_columns(row_items, column_centers, column_tolerance)
        table_data.append(row_data)
    
    return table_data


def extract_table_data_easyocr(detections, row_tolerance=20, column_tolerance=50):
    """Extract structured table data from EasyOCR detections."""
    # Convert EasyOCR format to Surya-like format
    class TextLine:
        def __init__(self, bbox, text):
            self.bbox = bbox  # [x1, y1, x2, y2]
            self.text = text
    
    text_lines = []
    for detection in detections:
        bbox_points = detection[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        text = detection[1]
        
        # Convert to [x1, y1, x2, y2] format
        x_coords = [point[0] for point in bbox_points]
        y_coords = [point[1] for point in bbox_points]
        bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
        
        text_lines.append(TextLine(bbox, text))
    
    return extract_table_data_surya(text_lines, row_tolerance, column_tolerance)


def clean_price(price_str):
    """Extract numeric price from text."""
    if not price_str:
        return None
    price_match = re.search(r'(\d+\.?\d*)', str(price_str).replace('$', '').replace(',', ''))
    if price_match:
        try:
            return float(price_match.group(1))
        except:
            return None
    return None


def structure_table_data(table_data, page_num):
    """Structure the extracted table data into a proper format."""
    structured_rows = []
    
    for row in table_data:
        if not row or all(not cell.strip() for cell in row):
            continue
        
        non_empty = [cell.strip() for cell in row if cell.strip()]
        
        if len(non_empty) == 0:
            continue
        
        row_dict = {
            'Page': page_num,
            'Product_Name': '',
            'Quantity': '',
            'Unit_Price_USD': None,
            'Raw_Data': ' | '.join(non_empty)  # Keep raw data for reference
        }
        
        # Find price column
        price_col = None
        for idx, cell in enumerate(row):
            if '$' in str(cell) or re.search(r'\d+\.\d+', str(cell)):
                price_col = idx
                row_dict['Unit_Price_USD'] = clean_price(cell)
                break
        
        # Find product name (usually contains Khmer characters)
        product_col = None
        for idx, cell in enumerate(row):
            if cell.strip() and idx != price_col:
                if len(cell.strip()) > 5 or any('\u1780' <= char <= '\u17FF' for char in cell):
                    product_col = idx
                    row_dict['Product_Name'] = cell.strip()
                    break
        
        # Find quantity
        for idx, cell in enumerate(row):
            if cell.strip() and idx != price_col and idx != product_col:
                row_dict['Quantity'] = cell.strip()
                break
        
        # Fallback: simple assignment
        if not row_dict['Product_Name'] and len(non_empty) >= 2:
            row_dict['Product_Name'] = non_empty[0] if len(non_empty) > 0 else ''
            row_dict['Quantity'] = non_empty[1] if len(non_empty) > 1 else ''
            if len(non_empty) > 2:
                row_dict['Unit_Price_USD'] = clean_price(non_empty[-1])
            elif len(non_empty) == 2:
                price = clean_price(non_empty[1])
                if price:
                    row_dict['Unit_Price_USD'] = price
                    row_dict['Quantity'] = ''
        
        structured_rows.append(row_dict)
    
    return structured_rows


def process_pdf_with_surya(pdf_path, output_excel):
    """Process PDF using Surya OCR."""
    print("Loading Surya AI Models...")
    foundation = FoundationPredictor()
    detector = DetectionPredictor()
    recognizer = RecognitionPredictor(foundation)
    print("Models loaded.")
    
    print(f"Converting PDF to images (DPI={DPI})...")
    images = convert_from_path(pdf_path, dpi=DPI)
    print(f"Converted {len(images)} pages to images.")
    
    all_structured_data = []
    
    for page_num, img in enumerate(images, 1):
        print(f"Processing page {page_num}/{len(images)}...")
        
        try:
            img_rgb = img.convert("RGB")
            result = recognizer([img_rgb], det_predictor=detector)[0]
            
            table_data = extract_table_data_surya(
                result.text_lines,
                row_tolerance=ROW_TOLERANCE,
                column_tolerance=COLUMN_TOLERANCE
            )
            
            structured_rows = structure_table_data(table_data, page_num)
            all_structured_data.extend(structured_rows)
            
            print(f"  Extracted {len(structured_rows)} rows from page {page_num}")
            
        except Exception as e:
            print(f"  Error processing page {page_num}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save to Excel
    if all_structured_data:
        print(f"\nSaving to Excel: {output_excel}")
        df = pd.DataFrame(all_structured_data)
        df.to_excel(output_excel, index=False, engine='openpyxl')
        print(f"Excel file saved: {output_excel}")
        print(f"Total rows extracted: {len(df)}")
    else:
        print("No data extracted.")
    
    return all_structured_data


def process_pdf_with_easyocr(pdf_path, output_excel):
    """Process PDF using EasyOCR."""
    print("Initializing EasyOCR (this may take a minute on first run)...")
    reader = easyocr.Reader(['km', 'en'])  # Khmer and English
    print("EasyOCR initialized.")
    
    print(f"Converting PDF to images (DPI={DPI})...")
    images = convert_from_path(pdf_path, dpi=DPI)
    print(f"Converted {len(images)} pages to images.")
    
    all_structured_data = []
    
    for page_num, img in enumerate(images, 1):
        print(f"Processing page {page_num}/{len(images)}...")
        
        try:
            img_array = np.array(img)
            detections = reader.readtext(img_array, detail=1)
            
            table_data = extract_table_data_easyocr(
                detections,
                row_tolerance=ROW_TOLERANCE,
                column_tolerance=COLUMN_TOLERANCE
            )
            
            structured_rows = structure_table_data(table_data, page_num)
            all_structured_data.extend(structured_rows)
            
            print(f"  Extracted {len(structured_rows)} rows from page {page_num}")
            
        except Exception as e:
            print(f"  Error processing page {page_num}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save to Excel
    if all_structured_data:
        print(f"\nSaving to Excel: {output_excel}")
        df = pd.DataFrame(all_structured_data)
        df.to_excel(output_excel, index=False, engine='openpyxl')
        print(f"Excel file saved: {output_excel}")
        print(f"Total rows extracted: {len(df)}")
    else:
        print("No data extracted.")
    
    return all_structured_data


def main():
    parser = argparse.ArgumentParser(description='Convert Khmer PDF to Excel')
    parser.add_argument('pdf_path', help='Path to the PDF file')
    parser.add_argument('-o', '--output', help='Output Excel file path (default: <pdf_name>.xlsx)')
    parser.add_argument('--ocr', choices=['surya', 'easyocr', 'auto'], default='auto',
                       help='OCR engine to use (default: auto)')
    
    args = parser.parse_args()
    
    pdf_path = args.pdf_path
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found: {pdf_path}")
        return
    
    # Determine output file
    if args.output:
        output_excel = args.output
    else:
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_excel = f"{base_name}.xlsx"
    
    # Determine OCR engine
    ocr_engine = args.ocr
    if ocr_engine == 'auto':
        if SURYA_AVAILABLE:
            ocr_engine = 'surya'
            print("Using Surya OCR (auto-detected)")
        elif EASYOCR_AVAILABLE:
            ocr_engine = 'easyocr'
            print("Using EasyOCR (auto-detected)")
        else:
            print("Error: No OCR engine available. Please install either 'surya' or 'easyocr'")
            return
    
    # Process PDF
    if ocr_engine == 'surya':
        if not SURYA_AVAILABLE:
            print("Error: Surya not available. Install with: pip install surya-ocr")
            return
        process_pdf_with_surya(pdf_path, output_excel)
    elif ocr_engine == 'easyocr':
        if not EASYOCR_AVAILABLE:
            print("Error: EasyOCR not available. Install with: pip install easyocr")
            return
        process_pdf_with_easyocr(pdf_path, output_excel)


if __name__ == "__main__":
    main()