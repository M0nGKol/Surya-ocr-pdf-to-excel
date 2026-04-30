import os
import csv
import time
import re
import pandas as pd
from PIL import Image


from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor

IMAGE_FOLDER = 'data/Construction Materials Suppliers'       
OUTPUT_CSV = 'khmer_suppliers_data_formatted.csv'
OUTPUT_EXCEL = 'khmer_suppliers_data_formatted.xlsx'
ROW_TOLERANCE = 20            
COLUMN_TOLERANCE = 50  # Tolerance for grouping items into columns
BATCH_SIZE = 10               
COOLDOWN_SECONDS = 240       

def extract_page_number(filename):
    """Extract page number from filename (e.g., 'តារាតម្លៃថ្មី (N)_01.26_compressed_page-0001.jpg' -> 0207)."""
    match = re.search(r'page-(\d+)', filename)
    if match:
        return int(match.group(1))
    return 999999  

def get_row_y(row_items):
    """Helper to get the average Y center of a row."""
    if not row_items: return 0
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
    
    # Collect all X positions
    all_x_positions = []
    for row in rows:
        for item in row:
            all_x_positions.append(get_column_x(item))
    
    if not all_x_positions:
        return []
    
    # Sort and find column centers
    all_x_positions.sort()
    column_centers = []
    
    for x in all_x_positions:
        # Check if this x is close to any existing column center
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
        # Find the closest column
        min_dist = float('inf')
        best_col = 0
        
        for idx, col_x in enumerate(column_centers):
            dist = abs(item_x - col_x)
            if dist < min_dist and dist < column_tolerance:
                min_dist = dist
                best_col = idx
        
        if min_dist < column_tolerance:
            # Append to existing content in that column (for multi-word cells)
            if row_data[best_col]:
                row_data[best_col] += ' ' + item.text
            else:
                row_data[best_col] = item.text
    
    return row_data

def extract_table_data(text_lines, row_tolerance=20, column_tolerance=50):
    """Extract structured table data from OCR text lines."""
    rows = sort_into_rows(text_lines, tolerance=row_tolerance)
    
    if not rows:
        return []
    
    # Detect column positions from all rows
    column_centers = detect_columns(rows, column_tolerance)
    
    if not column_centers:
        # Fallback: just return rows as-is
        return [[item.text for item in row] for row in rows]
    
    # Assign each row to columns
    table_data = []
    for row_items in rows:
        row_data = assign_to_columns(row_items, column_centers, column_tolerance)
        table_data.append(row_data)
    
    return table_data

def clean_price(price_str):
    """Extract numeric price from text."""
    if not price_str:
        return None
    # Remove $, spaces, and extract numbers
    price_match = re.search(r'(\d+\.?\d*)', str(price_str).replace('$', '').replace(',', ''))
    if price_match:
        try:
            return float(price_match.group(1))
        except:
            return None
    return None

def structure_table_data(table_data, filename):
    """Structure the extracted table data into a proper format."""
    structured_rows = []
    
    # Skip header row if it exists (usually first row)
    # Process rows and try to identify columns
    for row in table_data:
        if not row or all(not cell.strip() for cell in row):
            continue
        
        # Filter out empty cells
        non_empty = [cell.strip() for cell in row if cell.strip()]
        
        if len(non_empty) == 0:
            continue
        
        # Try to identify columns based on content patterns
        # Column 0: Usually image (skip or mark)
        # Column 1: Product name (usually Khmer text)
        # Column 2: Quantity (may contain numbers and Khmer text)
        # Column 3: Price (contains $ or numbers)
        
        row_dict = {
            'Filename': filename,
            'Product_Name': '',
            'Quantity': '',
            'Unit_Price_USD': None
        }
        
        # Find price column (usually last or contains $)
        price_col = None
        for idx, cell in enumerate(row):
            if '$' in str(cell) or re.search(r'\d+\.\d+', str(cell)):
                price_col = idx
                row_dict['Unit_Price_USD'] = clean_price(cell)
                break
        
        # Find product name (usually first non-empty after image column)
        # Product name is usually longer text in Khmer
        product_col = None
        for idx, cell in enumerate(row):
            if cell.strip() and idx != price_col:
                # Check if it looks like a product name (contains Khmer characters or longer text)
                if len(cell.strip()) > 5 or any('\u1780' <= char <= '\u17FF' for char in cell):
                    product_col = idx
                    row_dict['Product_Name'] = cell.strip()
                    break
        
        # Find quantity (remaining column)
        for idx, cell in enumerate(row):
            if cell.strip() and idx != price_col and idx != product_col:
                row_dict['Quantity'] = cell.strip()
                break
        
        # If we couldn't identify columns, use a simpler approach
        if not row_dict['Product_Name'] and len(non_empty) >= 2:
            # Assume: first is product, second is quantity, last is price
            row_dict['Product_Name'] = non_empty[0] if len(non_empty) > 0 else ''
            row_dict['Quantity'] = non_empty[1] if len(non_empty) > 1 else ''
            if len(non_empty) > 2:
                row_dict['Unit_Price_USD'] = clean_price(non_empty[-1])
            elif len(non_empty) == 2:
                # Check if second is price
                price = clean_price(non_empty[1])
                if price:
                    row_dict['Unit_Price_USD'] = price
                    row_dict['Quantity'] = ''
        
        structured_rows.append(row_dict)
    
    return structured_rows

def main():

    print("Loading AI Models... ")
    foundation = FoundationPredictor()
    detector = DetectionPredictor()
    recognizer = RecognitionPredictor(foundation)
    print("Models loaded.")


    if not os.path.exists(IMAGE_FOLDER):
        print(f"Error: Folder '{IMAGE_FOLDER}' not found.")
        return

    valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
    all_files = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(valid_exts)]
    all_files.sort(key=extract_page_number)
    total_files = len(all_files)
    
    print(f" Found {total_files} images.")
    print(f" Plan: Batches of {BATCH_SIZE} with {COOLDOWN_SECONDS/60:.0f} min cooldowns.")
    print(f" Files will be processed in order from page 0001 to {str(extract_page_number(all_files[-1])).zfill(4) if all_files else '0001'}")

    # Initialize data storage
    all_structured_data = []
    
    # Also keep CSV for backward compatibility
    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(["Filename", "Product_Name", "Quantity", "Unit_Price_USD"])

    for i in range(0, total_files, BATCH_SIZE):
        batch_files = all_files[i : i + BATCH_SIZE]
        current_batch_num = (i // BATCH_SIZE) + 1
        
        print(f"\n STARTING BATCH {current_batch_num} (Images {i+1} to {min(i+BATCH_SIZE, total_files)})")
        
        batch_data = []
        
        for idx, filename in enumerate(batch_files):
            global_index = i + idx + 1
            print(f"   [{global_index}/{total_files}] Processing {filename}...")
            
            try:
                image_path = os.path.join(IMAGE_FOLDER, filename)
                img = Image.open(image_path).convert("RGB")
                
                result = recognizer([img], det_predictor=detector)[0]
                
                # Extract table structure
                table_data = extract_table_data(
                    result.text_lines, 
                    row_tolerance=ROW_TOLERANCE,
                    column_tolerance=COLUMN_TOLERANCE
                )
                
                # Structure the data
                structured_rows = structure_table_data(table_data, filename)
                batch_data.extend(structured_rows)
                all_structured_data.extend(structured_rows)
                
                # Also write to CSV
                with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    for row_dict in structured_rows:
                        writer.writerow([
                            row_dict['Filename'],
                            row_dict['Product_Name'],
                            row_dict['Quantity'],
                            row_dict['Unit_Price_USD'] if row_dict['Unit_Price_USD'] is not None else ''
                        ])
                    writer.writerow([])  # Empty row separator
                
            except Exception as e:
                print(f"   Error on {filename}: {e}")
                import traceback
                traceback.print_exc()
                with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    writer.writerow([filename, "ERROR", "", ""])

        if i + BATCH_SIZE < total_files:
            print(f"\n  Batch {current_batch_num} done. CPU COOLDOWN STARTING ({COOLDOWN_SECONDS/60:.0f} mins)...")
            
            for remaining in range(COOLDOWN_SECONDS, 0, -10):
                print(f"   Cooling down... {remaining} seconds left", end='\r')
                time.sleep(10) 
            print("\n Cooldown finished. Resuming work!")

    # Save to Excel
    if all_structured_data:
        print(f"\n Saving structured data to Excel...")
        df = pd.DataFrame(all_structured_data)
        df.to_excel(OUTPUT_EXCEL, index=False, engine='openpyxl')
        print(f" Excel file saved: {OUTPUT_EXCEL}")
        print(f" Total rows extracted: {len(df)}")
    
    print(f"\n ALL DONE! {total_files} images processed.")
    print(f" CSV data saved to: {OUTPUT_CSV}")
    if all_structured_data:
        print(f" Excel data saved to: {OUTPUT_EXCEL}")

if __name__ == "__main__":
    main()