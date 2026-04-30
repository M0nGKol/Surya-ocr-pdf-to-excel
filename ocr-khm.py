import cv2 
import pytesseract

img = cv2.imread('data/ឃ្លាំង RBK A1.docx1 - Copy_page-0001.jpg')

# Adding custom options
custom_config = r'-l khm+eng --oem 1'
# custom_config = r'-l khm+eng --oem 1'
text = pytesseract.image_to_string(img, config=custom_config).split("\n")
print(text)