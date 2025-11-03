#!/usr/bin/env python3
"""
PDF Content Extractor
A comprehensive tool for extracting all content from PDF files using PyPDF2.
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

try:
    import PyPDF2
except ImportError:
    print("Error: PyPDF2 is not installed. Please run: pip install -r requirements.txt")
    sys.exit(1)


class PDFExtractor:
    """A comprehensive PDF content extractor using PyPDF2."""
    
    def __init__(self, pdf_path: str):
        """Initialize the PDF extractor with a PDF file path."""
        self.pdf_path = Path(pdf_path)
        self.pdf_reader = None
        self._load_pdf()
    
    def _load_pdf(self) -> None:
        """Load the PDF file and create a reader object."""
        try:
            if not self.pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")
            
            if not self.pdf_path.suffix.lower() == '.pdf':
                raise ValueError(f"File is not a PDF: {self.pdf_path}")
            
            # Read the file content into memory first
            with open(self.pdf_path, 'rb') as file:
                pdf_content = file.read()
            
            # Create a BytesIO object for PyPDF2
            import io
            pdf_stream = io.BytesIO(pdf_content)
            self.pdf_reader = PyPDF2.PdfReader(pdf_stream)
            
            if len(self.pdf_reader.pages) == 0:
                raise ValueError("PDF file appears to be empty or corrupted")
                
        except Exception as e:
            raise Exception(f"Failed to load PDF: {str(e)}")
    
    def extract_text(self) -> str:
        """Extract all text content from the PDF."""
        try:
            text_content = []
            for page_num, page in enumerate(self.pdf_reader.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        # Clean up the text and handle encoding issues
                        cleaned_text = page_text.strip()
                        # Remove any problematic characters
                        cleaned_text = ''.join(char for char in cleaned_text if ord(char) < 65536)
                        text_content.append(f"--- Page {page_num} ---\n{cleaned_text}\n")
                    else:
                        text_content.append(f"--- Page {page_num} ---\n[No text content found]\n")
                except Exception as e:
                    text_content.append(f"--- Page {page_num} ---\n[Error extracting text: {str(e)}]\n")
            
            return "\n".join(text_content)
        except Exception as e:
            raise Exception(f"Failed to extract text: {str(e)}")
    
    def extract_metadata(self) -> Dict:
        """Extract metadata from the PDF."""
        try:
            metadata = {}
            if self.pdf_reader.metadata:
                for key, value in self.pdf_reader.metadata.items():
                    # Convert PyPDF2 metadata objects to strings
                    try:
                        if hasattr(value, 'decode'):
                            # Try different encodings
                            try:
                                metadata[key] = value.decode('utf-8', errors='ignore')
                            except UnicodeDecodeError:
                                try:
                                    metadata[key] = value.decode('latin-1', errors='ignore')
                                except UnicodeDecodeError:
                                    metadata[key] = value.decode('cp1252', errors='ignore')
                        else:
                            metadata[key] = str(value)
                    except Exception:
                        # If all else fails, use a safe string representation
                        metadata[key] = str(value)[:100]  # Limit length
            else:
                metadata = {}
            
            # Add additional information
            metadata['total_pages'] = len(self.pdf_reader.pages)
            metadata['file_size'] = self.pdf_path.stat().st_size
            metadata['file_name'] = self.pdf_path.name
            
            return metadata
        except Exception as e:
            raise Exception(f"Failed to extract metadata: {str(e)}")
    
    def extract_page_info(self) -> List[Dict]:
        """Extract detailed information about each page."""
        try:
            page_info = []
            for page_num, page in enumerate(self.pdf_reader.pages, 1):
                try:
                    page_data = {
                        'page_number': page_num,
                        'text_length': len(page.extract_text()) if page.extract_text() else 0,
                        'rotation': page.rotation,
                        'mediabox': str(page.mediabox) if hasattr(page, 'mediabox') else None,
                        'cropbox': str(page.cropbox) if hasattr(page, 'cropbox') else None,
                    }
                    page_info.append(page_data)
                except Exception as e:
                    page_info.append({
                        'page_number': page_num,
                        'error': f"Failed to extract page info: {str(e)}"
                    })
            
            return page_info
        except Exception as e:
            raise Exception(f"Failed to extract page information: {str(e)}")
    
    def extract_all_content(self) -> Dict:
        """Extract all available content from the PDF."""
        try:
            content = {
                'file_info': {
                    'file_path': str(self.pdf_path),
                    'file_name': self.pdf_path.name,
                    'file_size': self.pdf_path.stat().st_size
                },
                'metadata': self.extract_metadata(),
                'text_content': self.extract_text(),
                'page_info': self.extract_page_info()
            }
            return content
        except Exception as e:
            raise Exception(f"Failed to extract all content: {str(e)}")


def save_to_file(content: str, output_path: str) -> None:
    """Save content to a file."""
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            file.write(content)
        print(f"Content saved to: {output_path}")
    except Exception as e:
        print(f"Error saving to file: {str(e)}")


def save_json(data: Dict, output_path: str) -> None:
    """Save data as JSON to a file."""
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
        print(f"JSON data saved to: {output_path}")
    except Exception as e:
        print(f"Error saving JSON: {str(e)}")


def main():
    """Main function to handle command-line interface."""
    parser = argparse.ArgumentParser(
        description="Extract all content from PDF files using PyPDF2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pdf_extractor.py document.pdf
  python pdf_extractor.py document.pdf -o extracted_text.txt
  python pdf_extractor.py document.pdf -j -o data.json
  python pdf_extractor.py document.pdf -m -o metadata.json
  python pdf_extractor.py document.pdf -a -o all_content.json
        """
    )
    
    parser.add_argument('pdf_file', help='Path to the PDF file to extract content from')
    parser.add_argument('-o', '--output', help='Output file path (optional)')
    parser.add_argument('-t', '--text-only', action='store_true', 
                       help='Extract only text content')
    parser.add_argument('-m', '--metadata-only', action='store_true',
                       help='Extract only metadata')
    parser.add_argument('-j', '--json', action='store_true',
                       help='Output in JSON format')
    parser.add_argument('-a', '--all', action='store_true',
                       help='Extract all content (text, metadata, page info)')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    try:
        # Initialize the PDF extractor
        extractor = PDFExtractor(args.pdf_file)
        
        if args.verbose:
            print(f"Processing PDF: {args.pdf_file}")
            print(f"Total pages: {len(extractor.pdf_reader.pages)}")
        
        # Determine what to extract based on arguments
        if args.metadata_only:
            content = extractor.extract_metadata()
            output_content = json.dumps(content, indent=2, ensure_ascii=False)
            output_file = args.output or f"{Path(args.pdf_file).stem}_metadata.json"
            
        elif args.text_only:
            content = extractor.extract_text()
            output_content = content
            output_file = args.output or f"{Path(args.pdf_file).stem}_text.txt"
            
        elif args.all or (not args.metadata_only and not args.text_only):
            content = extractor.extract_all_content()
            if args.json or not args.output:
                output_content = json.dumps(content, indent=2, ensure_ascii=False)
                output_file = args.output or f"{Path(args.pdf_file).stem}_all_content.json"
            else:
                # Format as readable text
                output_content = f"PDF Content Extraction Report\n"
                output_content += f"File: {content['file_info']['file_name']}\n"
                output_content += f"Size: {content['file_info']['file_size']} bytes\n"
                output_content += f"Pages: {content['metadata']['total_pages']}\n\n"
                
                output_content += "METADATA:\n"
                output_content += "=" * 50 + "\n"
                for key, value in content['metadata'].items():
                    output_content += f"{key}: {value}\n"
                
                output_content += "\nTEXT CONTENT:\n"
                output_content += "=" * 50 + "\n"
                output_content += content['text_content']
                
                output_file = args.output or f"{Path(args.pdf_file).stem}_extracted.txt"
        
        # Output the content
        if args.output or args.json or args.all:
            save_to_file(output_content, output_file)
        else:
            print(output_content)
            
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
