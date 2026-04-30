import easyocr
import numpy as np
import os
from pdf2image import convert_from_path

# Get the script directory and construct file path
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, 'data')
pdf_path = os.path.join(data_dir, 'ឃ្លាំង RBK A1.docx1 - Copy.pdf')

# 1. Convert PDF to Image (This kills the bad text layer)
# poppler_path needed for Windows users
images = convert_from_path(pdf_path, dpi=300)

# 2. Initialize OCR for Khmer (km) and English (en)
reader = easyocr.Reader(['km', 'en'])

# 3. Extract text from the first page image
# detail=0 gives just text. detail=1 gives coordinates for table building.
text_output = reader.readtext(np.array(images[0]), detail=0)

print(text_output)

