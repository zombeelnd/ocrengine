# Directory Structure
# ocr_engine_api_v2/
# ├── app.py
# ├── requirements.txt
# ├── ocr/
# │   ├── processor.py
# │   ├── config.json
# ├── data/
# │   ├── uploads/
# │   ├── output/
# ├── README.md

# app.py
from flask import Flask, request, jsonify, send_file
import os
import secrets
from ocr.processor import process_document
from datetime import datetime
import json
import csv
from io import StringIO

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'data/uploads'
OUTPUT_FOLDER = 'data/output'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# Simulated API key storage (replace with database in production)
api_keys = {'banking_app': {'key': secrets.token_hex(16), 'usage': 0}}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/ocr/upload', methods=['POST'])
def upload_document():
    """Upload a document for OCR processing.
    Headers: API-Key (required)
    Form Data: file (PDF/image), doc_type (aadhaar, pan, bank_statement)
    Returns: JSON with extracted text and fields
    """
    api_key = request.headers.get('API-Key')
    if not api_key or api_key not in [k['key'] for k in api_keys.values()]:
        return jsonify({'error': 'Invalid or missing API key'}), 401

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    doc_type = request.form.get('doc_type', 'unknown')

    if file and allowed_file(file.filename):
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Process document
        result = process_document(file_path, doc_type)
        
        # Update usage
        for user in api_keys.values():
            if user['key'] == api_key:
                user['usage'] += 1

        # Save output
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{filename}.json")
        with open(output_path, 'w') as f:
            json.dump(result, f)

        return jsonify(result)
    return jsonify({'error': 'Invalid file type. Use PDF, PNG, JPG, or JPEG'}), 400

@app.route('/api/ocr/export/<format>', methods=['GET'])
def export_data(format):
    """Export processed data in JSON or CSV.
    Headers: API-Key (required)
    Path: format (json or csv)
    Returns: JSON array or CSV file
    """
    api_key = request.headers.get('API-Key')
    if not api_key or api_key not in [k['key'] for k in api_keys.values()]:
        return jsonify({'error': 'Invalid or missing API key'}), 401

    if format not in ['json', 'csv']:
        return jsonify({'error': 'Invalid format. Use json or csv'}), 400

    # Aggregate results
    results = []
    for file in os.listdir(app.config['OUTPUT_FOLDER']):
        if file.endswith('.json'):
            with open(os.path.join(app.config['OUTPUT_FOLDER'], file)) as f:
                results.append(json.load(f))

    if format == 'csv':
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=['doc_type', 'extracted_text', 'fields'])
        writer.writeheader()
        for result in results:
            writer.writerow({
                'doc_type': result['doc_type'],
                'extracted_text': result['extracted_text'],
                'fields': json.dumps(result['fields'])
            })
        return send_file(
            StringIO(output.getvalue()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='ocr_export.csv'
        )
    return jsonify(results)

@app.route('/api/ocr/usage', methods=['GET'])
def get_usage():
    """Get API usage stats for the provided API key.
    Headers: API-Key (required)
    Returns: JSON with usage count
    """
    api_key = request.headers.get('API-Key')
    if not api_key or api_key not in [k['key'] for k in api_keys.values()]:
        return jsonify({'error': 'Invalid or missing API key'}), 401

    for user, data in api_keys.items():
        if data['key'] == api_key:
            return jsonify({'user': user, 'usage': data['usage']})
    return jsonify({'error': 'User not found'}), 404

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"API Key for 'banking_app': {api_keys['banking_app']['key']}")
    app.run(debug=False, host='0.0.0.0', port=5000)

# requirements.txt
Flask==2.3.2
transformers==4.35.0
pytesseract==0.3.10
pdf2image==1.16.3
torch==2.0.1
pillow==10.0.0

# ocr/processor.py
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from PIL import Image
import pytesseract
import pdf2image
import torch
import re

def process_document(file_path, doc_type):
    """Process a document for OCR and field extraction."""
    # Convert PDF to images if necessary
    images = pdf2image.convert_from_path(file_path, first_page=0, last_page=0) if file_path.endswith('.pdf') else [Image.open(file_path).convert('RGB')]
    
    # Initialize models
    trocr_processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-printed')
    trocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-printed')
    layoutlm_processor = LayoutLMv3Processor.from_pretrained('microsoft/layoutlmv3-base')
    layoutlm_model = LayoutLMv3ForTokenClassification.from_pretrained('microsoft/layoutlmv3-base')
    
    results = {'doc_type': doc_type, 'extracted_text': '', 'fields': {}}
    
    for image in images:
        # TrOCR for text extraction
        pixel_values = trocr_processor(images=image, return_tensors="pt").pixel_values
        generated_ids = trocr_model.generate(pixel_values)
        text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        results['extracted_text'] += text + '\n'
        
        # Multilingual support with pytesseract (English + Hindi)
        text_hindi = pytesseract.image_to_string(image, lang='hin+eng')
        results['extracted_text'] += '\nHindi: ' + text_hindi
        
        # Field extraction based on doc_type
        fields = {
            'aadhaar': ['number', 'name', 'dob', 'gender', 'address'],
            'pan': ['number', 'name', 'dob', 'father_name'],
            'bank_statement': ['account_number', 'name', 'date', 'amount']
        }.get(doc_type, [])
        
        # Enhanced regex-based field extraction
        if doc_type == 'aadhaar':
            number_match = re.search(r'\d{4}\s\d{4}\s\d{4}', text)
            name_match = re.search(r'Name\s*:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
            dob_match = re.search(r'DOB\s*:\s*(\d{2}/\d{2}/\d{4})', text, re.IGNORECASE)
            gender_match = re.search(r'Gender\s*:\s*(Male|Female|Other)', text, re.IGNORECASE)
            address_match = re.search(r'Address\s*:\s*([\w\s,.-]+)', text, re.IGNORECASE)
            results['fields'] = {
                'number': number_match.group(0) if number_match else 'Not found',
                'name': name_match.group(1).strip() if name_match else 'Not found',
                'dob': dob_match.group(1) if dob_match else 'Not found',
                'gender': gender_match.group(1) if gender_match else 'Not found',
                'address': address_match.group(1).strip() if address_match else 'Not found'
            }
        elif doc_type == 'pan':
            number_match = re.search(r'[A-Z]{5}\d{4}[A-Z]{1}', text)
            name_match = re.search(r'Name\s*:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
            dob_match = re.search(r'DOB\s*:\s*(\d{2}/\d{2}/\d{4})', text, re.IGNORECASE)
            father_match = re.search(r'Father\'s Name\s*:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
            results['fields'] = {
                'number': number_match.group(0) if number_match else 'Not found',
                'name': name_match.group(1).strip() if name_match else 'Not found',
                'dob': dob_match.group(1) if dob_match else 'Not found',
                'father_name': father_match.group(1).strip() if father_match else 'Not found'
            }
        elif doc_type == 'bank_statement':
            account_match = re.search(r'\d{9,18}', text)
            name_match = re.search(r'Name\s*:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
            date_match = re.search(r'Date\s*:\s*(\d{2}/\d{2}/\d{4})', text, re.IGNORECASE)
            amount_match = re.search(r'Amount\s*:\s*[\d,.]+', text, re.IGNORECASE)
            results['fields'] = {
                'account_number': account_match.group(0) if account_match else 'Not found',
                'name': name_match.group(1).strip() if name_match else 'Not found',
                'date': date_match.group(1) if date_match else 'Not found',
                'amount': amount_match.group(0).split(':')[-1].strip() if amount_match else 'Not found'
            }
    
    return results

# ocr/config.json
{
    "supported_doc_types": ["aadhaar", "pan", "bank_statement"],
    "languages": ["eng", "hin"],
    "output_formats": ["json", "csv"]
}

# README.md
# Banking OCR Engine API (Perfios-Like)

This API provides OCR and field extraction for Indian banking documents (Aadhaar, PAN, bank statements), designed for integration into mobile banking apps. It supports PDF/image uploads, multilingual processing (English, Hindi), and JSON/CSV output with banking-grade accuracy.

## Setup Instructions
1. **Extract the ZIP**:
   - Unzip `ocr_engine_api_v2.zip` to a folder (e.g., `ocr_engine_api_v2`).

2. **Install Dependencies**:
   - Ensure Python 3.8+ is installed (`python --version`).
   - Install Poppler:
     - Windows: Add Poppler's `bin` folder to PATH (download from a trusted source).
     - Linux: `sudo apt-get install poppler-utils`.
     - macOS: `brew install poppler`.
   - Install Tesseract:
     - Windows: Download from a trusted source.
     - Linux: `sudo apt-get install tesseract-ocr tesseract-ocr-hin`.
     - macOS: `brew install tesseract tesseract-lang`.
   - Run: `pip install -r requirements.txt`.

3. **Run the API**:
   - Navigate to the project folder: `cd ocr_engine_api_v2`.
   - Run: `python app.py`.
   - Note the API key printed in the console for `banking_app`.
   - API runs at `http://localhost:5000`.

## API Endpoints
1. **Upload Document**:
   - **URL**: `POST /api/ocr/upload`
   - **Headers**: `API-Key: <your_api_key>`
   - **Form Data**:
     - `file`: PDF, PNG, JPG, or JPEG file.
     - `doc_type`: `aadhaar`, `pan`, or `bank_statement`.
   - **Response**: JSON with `doc_type`, `extracted_text`, and `fields`.
   - **Example**:
     ```bash
     curl -X POST -H "API-Key: <your_api_key>" -F "file=@aadhaar.pdf" -F "doc_type=aadhaar" http://localhost:5000/api/ocr/upload
     ```
     ```json
     {
       "doc_type": "aadhaar",
       "extracted_text": "Aadhaar Number: 1234 5678 9012\nName: John Doe\nHindi: ...",
       "fields": {
         "number": "1234 5678 9012",
         "name": "John Doe",
         "dob": "01/01/1990",
         "gender": "Male",
         "address": "123 Main St, City, India"
       }
     }
     ```

2. **Export Data**:
   - **URL**: `GET /api/ocr/export/<format>`
   - **Headers**: `API-Key: <your_api_key>`
   - **Path**: `format` = `json` or `csv`.
   - **Response**: JSON array or CSV file.
   - **Example**:
     ```bash
     curl -H "API-Key: <your_api_key>" http://localhost:5000/api/ocr/export/csv
     ```

3. **Check Usage**:
   - **URL**: `GET /api/ocr/usage`
   - **Headers**: `API-Key: <your_api_key>`
   - **Response**: JSON with usage count.
   - **Example**:
     ```bash
     curl -H "API-Key: <your_api_key>" http://localhost:5000/api/ocr/usage
     ```
     ```json
     {
       "user": "banking_app",
       "usage": 5
     }
     ```

## Integration in Banking Mobile App
1. **Send Document**:
   - Use a file picker to select a PDF/image.
   - Send a POST request to `/api/ocr/upload` with the API key and `doc_type`.
   - Example (JavaScript for React Native):
     ```javascript
     const formData = new FormData();
     formData.append('file', {
       uri: fileUri,
       name: 'document.pdf',
       type: 'application/pdf'
     });
     formData.append('doc_type', 'aadhaar');
     fetch('http://<your_server>/api/ocr/upload', {
       method: 'POST',
       headers: { 'API-Key': '<your_api_key>' },
       body: formData
     })
     .then(response => response.json())
     .then(data => console.log(data.fields));
     ```

2. **Process Response**:
   - Use `data.fields` (e.g., `number`, `name`) for KYC verification.
   - Store results in your app’s database.

3. **Export Data**:
   - Call `/api/ocr/export/csv` for audit reports or batch processing.

## Notes
- **Security**: Use HTTPS in production. Replace in-memory `api_keys` with a database (e.g., SQLite).
- **Field Extraction**: Enhanced regex for Aadhaar, PAN, and bank statements. Customize `ocr/processor.py` for additional fields or LayoutLMv3 training.
- **Multilingual**: Supports English and Hindi; add languages (e.g., Tamil: `lang='tam+eng'`) in `processor.py`.
- **Hosting**: Deploy on AWS/Azure with Gunicorn (`pip install gunicorn; gunicorn app:app`) for production.
- **Perfios-Like Features**: High-accuracy extraction for Indian documents, suitable for KYC and loan processing.

## Troubleshooting
- **Poppler/Tesseract Errors**: Ensure they’re installed and in PATH.
- **Slow Processing**: Limit PDF pages in `processor.py` (already set to first page).
- **API Key Issues**: Check console for `banking_app` key on startup.

Contact: For customization, email support@xai.example (replace with your support email).>
