#!/usr/bin/env python3
"""
PDF Q&A API
Minimal Flask API for querying PDFs using Google Gemini.
"""

import os
from pathlib import Path
from flask import Flask, request, jsonify
 

# Import our PDF processing modules
from pdf_extractor import PDFExtractor
from pdf_qa_system import PDFQASystem

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Configuration
UPLOAD_FOLDER = 'uploads'
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Gemini API configuration
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.0-flash"

 

def process_pdf(file_path):
    """Process PDF file and return extracted content."""
    try:
        print(f"Processing PDF: {file_path}")  # Debug log
        
        # Extract PDF content
        print("Creating PDF extractor...")  # Debug log
        extractor = PDFExtractor(file_path)
        
        print("Extracting content...")  # Debug log
        content = extractor.extract_all_content()
        
        print(f"Content extracted: {len(content.get('text_content', ''))} characters")  # Debug log
        
        # Create a temporary text file for the Q&A system
        temp_text_file = file_path.replace('.pdf', '_extracted.txt')
        print(f"Creating text file: {temp_text_file}")  # Debug log
        
        with open(temp_text_file, 'w', encoding='utf-8') as f:
            f.write(content['text_content'])
        
        print("Creating Q&A system...")  # Debug log
        # Create Q&A system with the text file
        qa_system = PDFQASystem(GEMINI_API_KEY, temp_text_file, GEMINI_MODEL)
        
        print("PDF processing completed successfully!")  # Debug log
        return {
            'success': True,
            'content': content,
            'qa_system': qa_system,
            'text_file': temp_text_file,
            'file_name': Path(file_path).name,
            'total_pages': content['metadata']['total_pages'],
            'file_size': content['file_info']['file_size']
        }
    except Exception as e:
        print(f"Error in process_pdf: {str(e)}")  # Debug log
        import traceback
        traceback.print_exc()  # Print full traceback
        return {
            'success': False,
            'error': str(e)
        }

def _ensure_text_for_pdf(pdf_path: str) -> str:
    """Ensure there is an extracted text file for the given PDF, return its path."""
    try:
        base_txt = pdf_path.replace('.pdf', '_extracted.txt')
        if os.path.exists(base_txt):
            return base_txt
        extractor = PDFExtractor(pdf_path)
        content = extractor.extract_all_content()
        with open(base_txt, 'w', encoding='utf-8') as f:
            f.write(content['text_content'])
        return base_txt
    except Exception as e:
        raise Exception(f"Failed preparing text for {os.path.basename(pdf_path)}: {str(e)}")

def _build_corpus_from_uploads() -> str:
    """Scan uploads for PDFs, ensure text extracted, concatenate into a corpus file, return its path."""
    pdf_files = [os.path.join(UPLOAD_FOLDER, f) for f in os.listdir(UPLOAD_FOLDER) if f.lower().endswith('.pdf')]
    if not pdf_files:
        raise Exception("No PDFs found in uploads directory")
    text_paths = []
    for pdf in pdf_files:
        txt = _ensure_text_for_pdf(pdf)
        text_paths.append((pdf, txt))
    corpus_path = os.path.join(UPLOAD_FOLDER, '_all_extracted.txt')
    with open(corpus_path, 'w', encoding='utf-8') as out:
        for pdf, txt in text_paths:
            out.write(f"\n\n===== FILE: {os.path.basename(pdf)} =====\n\n")
            try:
                with open(txt, 'r', encoding='utf-8') as inp:
                    out.write(inp.read())
            except Exception:
                # Skip unreadable text files
                continue
    return corpus_path

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

@app.route('/api/query', methods=['POST'])
def api_query():
    """Answer a query by searching across PDFs in uploads directory."""
    try:
        data = request.get_json(silent=True) or {}
        query = (data.get('query') or data.get('question') or '').strip()
        if not query:
            return jsonify({'success': False, 'error': 'Missing query in request body'}), 400
        if not GEMINI_API_KEY:
            return jsonify({'success': False, 'error': 'GEMINI_API_KEY is not set'}), 500

        corpus_path = _build_corpus_from_uploads()
        qa_system = PDFQASystem(GEMINI_API_KEY, corpus_path, GEMINI_MODEL)
        result = qa_system.ask_question(query)

        return jsonify({
            'success': True,
            'query': result.get('question', query),
            'answer': result.get('answer', ''),
            'context_chunks_used': result.get('context_chunks_used', 0),
            'total_chunks': result.get('total_chunks', 0)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

 

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
