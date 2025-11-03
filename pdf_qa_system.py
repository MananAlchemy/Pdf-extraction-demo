#!/usr/bin/env python3
"""
PDF Q&A System using Google Gemini API
A comprehensive question-answering system for PDF documents.
"""

import argparse
import sys
import os
import json
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import requests

# Try to import google.generativeai, fallback to requests if not available
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-generativeai not installed. Using requests fallback.")


class PDFQASystem:
    """A question-answering system for PDF documents using Google Gemini API."""
    
    def __init__(self, api_key: str, pdf_text_file: str, model_name: str = "gemini-2.0-flash"):
        """Initialize the PDF Q&A system."""
        self.api_key = api_key
        self.pdf_text_file = Path(pdf_text_file)
        self.model_name = model_name
        self.pdf_content = ""
        self.chunks = []
        
        # Initialize Gemini if available
        if GEMINI_AVAILABLE:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)
        else:
            self.model = None
        
        self._load_pdf_content()
        self._create_chunks()
    
    def _load_pdf_content(self) -> None:
        """Load PDF content from the extracted text file."""
        try:
            if not self.pdf_text_file.exists():
                raise FileNotFoundError(f"PDF text file not found: {self.pdf_text_file}")
            
            with open(self.pdf_text_file, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Extract just the text content, skip metadata
            if "TEXT CONTENT:" in content:
                self.pdf_content = content.split("TEXT CONTENT:")[1].strip()
            else:
                self.pdf_content = content
                
            print(f"Loaded PDF content: {len(self.pdf_content)} characters")
            
        except Exception as e:
            raise Exception(f"Failed to load PDF content: {str(e)}")
    
    def _create_chunks(self, chunk_size: int = 4000, overlap: int = 200) -> None:
        """Split PDF content into manageable chunks for processing."""
        try:
            # Clean up the content
            content = re.sub(r'\n+', ' ', self.pdf_content)
            content = re.sub(r'\s+', ' ', content)
            
            # Split into chunks
            words = content.split()
            chunks = []
            
            for i in range(0, len(words), chunk_size - overlap):
                chunk = ' '.join(words[i:i + chunk_size])
                if chunk.strip():
                    chunks.append({
                        'text': chunk,
                        'start_word': i,
                        'end_word': min(i + chunk_size, len(words))
                    })
            
            self.chunks = chunks
            print(f"Created {len(chunks)} chunks for processing")
            
        except Exception as e:
            raise Exception(f"Failed to create chunks: {str(e)}")
    
    def _find_relevant_chunks(self, question: str, max_chunks: int = 3) -> List[Dict]:
        """Find the most relevant chunks for a given question."""
        try:
            # Simple keyword-based relevance scoring
            question_words = set(question.lower().split())
            scored_chunks = []
            
            for chunk in self.chunks:
                chunk_words = set(chunk['text'].lower().split())
                # Calculate relevance score based on word overlap
                overlap = len(question_words.intersection(chunk_words))
                score = overlap / len(question_words) if question_words else 0
                
                scored_chunks.append({
                    'chunk': chunk,
                    'score': score
                })
            
            # Sort by score and return top chunks
            scored_chunks.sort(key=lambda x: x['score'], reverse=True)
            return [item['chunk'] for item in scored_chunks[:max_chunks]]
            
        except Exception as e:
            print(f"Warning: Error finding relevant chunks: {str(e)}")
            return self.chunks[:max_chunks]
    
    def _call_gemini_api(self, prompt: str) -> str:
        """Call the Gemini API to get a response."""
        try:
            if GEMINI_AVAILABLE and self.model:
                # Use the official Google Generative AI library
                response = self.model.generate_content(prompt)
                return response.text
            else:
                # Fallback to direct API call using requests
                return self._call_gemini_api_requests(prompt)
                
        except Exception as e:
            raise Exception(f"Failed to call Gemini API: {str(e)}")
    
    def _call_gemini_api_requests(self, prompt: str) -> str:
        """Fallback method using requests to call Gemini API."""
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
            
            headers = {
                'Content-Type': 'application/json',
            }
            
            data = {
                "contents": [{
                    "parts": [{
                        "text": prompt
                    }]
                }]
            }
            
            params = {
                'key': self.api_key
            }
            
            response = requests.post(url, headers=headers, json=data, params=params)
            response.raise_for_status()
            
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
            
        except Exception as e:
            raise Exception(f"Failed to call Gemini API via requests: {str(e)}")
    
    def ask_question(self, question: str, context_chunks: int = 3) -> Dict:
        """Ask a question about the PDF content."""
        try:
            # Find relevant chunks
            relevant_chunks = self._find_relevant_chunks(question, context_chunks)
            
            # Prepare context
            context = "\n\n".join([chunk['text'] for chunk in relevant_chunks])
            
            # Create prompt
            prompt = f"""You are an AI assistant that answers questions strictly based on the provided PDF content.
Follow these rules exactly:
1) Use ONLY the content provided below as your source of truth.
2) Do NOT mention, reference, or hint at any page numbers, sections, locations, chunks, filenames, or where the content was found.
3) If the answer is not clearly supported by the provided content, respond exactly with: no information found
4) Keep the answer concise and factual, without citations or location details.
5) Write the answer entirely in past tense, converting future-tense statements into past tense while preserving meaning.

PDF Content:
{context}

Question: {question}

Answer:"""

            # Get response from Gemini
            answer = self._call_gemini_api(prompt)
            # Sanitize to avoid accidental location mentions and normalize unsure outputs
            try:
                import re
                if not answer or not answer.strip():
                    answer = "no information found"
                # Normalize various uncertain phrases to the exact required response
                unsure_patterns = [
                    r"i cannot find the answer",
                    r"cannot find the answer",
                    r"not found in the provided",
                    r"insufficient information",
                    r"i'm not sure",
                    r"i am not sure",
                    r"no info(?:rmation)? available",
                ]
                if any(re.search(p, answer, re.IGNORECASE) for p in unsure_patterns):
                    answer = "no information found"
                # Remove explicit page mentions like "Page 12" or "page 3"
                answer = re.sub(r"(?i)page\s*\d+", "", answer)
                # Remove bracketed page references like [Page 12] or (page 3)
                answer = re.sub(r"[\[(]{1}\s*(?i)page\s*\d+\s*[\])]{1}", "", answer)
                # Collapse excessive whitespace
                answer = re.sub(r"\s+", " ", answer).strip()
                if not answer:
                    answer = "no information found"
            except Exception:
                # On any sanitation error, fall back to original answer
                answer = answer or "no information found"
            
            return {
                'question': question,
                'answer': answer,
                'context_chunks_used': len(relevant_chunks),
                'total_chunks': len(self.chunks)
            }
            
        except Exception as e:
            return {
                'question': question,
                'answer': f"Error: {str(e)}",
                'context_chunks_used': 0,
                'total_chunks': len(self.chunks)
            }
    
    def get_summary(self) -> str:
        """Get a summary of the PDF content."""
        try:
            # Use first few chunks for summary
            summary_chunks = self.chunks[:5]
            context = "\n\n".join([chunk['text'] for chunk in summary_chunks])
            
            prompt = f"""Please provide a comprehensive summary of the following PDF content. 
Include the main topics, key points, and overall theme.

PDF Content:
{context}

Summary:"""

            return self._call_gemini_api(prompt)
            
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def get_key_topics(self) -> List[str]:
        """Extract key topics from the PDF."""
        try:
            # Use first few chunks for topic extraction
            topic_chunks = self.chunks[:3]
            context = "\n\n".join([chunk['text'] for chunk in topic_chunks])
            
            prompt = f"""Extract the main topics and themes from the following PDF content. 
Return them as a simple list, one topic per line.

PDF Content:
{context}

Topics:"""

            response = self._call_gemini_api(prompt)
            topics = [line.strip() for line in response.split('\n') if line.strip()]
            return topics[:10]  # Return top 10 topics
            
        except Exception as e:
            return [f"Error extracting topics: {str(e)}"]


def interactive_mode(qa_system: PDFQASystem) -> None:
    """Run the Q&A system in interactive mode."""
    print("\n" + "="*60)
    print("PDF Q&A System - Interactive Mode")
    print("="*60)
    print("Type 'quit', 'exit', or 'q' to stop")
    print("Type 'summary' to get a PDF summary")
    print("Type 'topics' to get key topics")
    print("="*60)
    
    while True:
        try:
            question = input("\n🤔 Ask a question about the PDF: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if question.lower() == 'summary':
                print("\n📄 Generating PDF summary...")
                summary = qa_system.get_summary()
                print(f"\n📋 Summary:\n{summary}")
                continue
            
            if question.lower() == 'topics':
                print("\n🏷️ Extracting key topics...")
                topics = qa_system.get_key_topics()
                print(f"\n📌 Key Topics:")
                for i, topic in enumerate(topics, 1):
                    print(f"{i}. {topic}")
                continue
            
            if not question:
                continue
            
            print(f"\n🔍 Searching for answer...")
            result = qa_system.ask_question(question)
            
            print(f"\n💡 Answer:")
            print(f"{result['answer']}")
            print(f"\n📊 Used {result['context_chunks_used']} chunks out of {result['total_chunks']} total chunks")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")


def main():
    """Main function to handle command-line interface."""
    parser = argparse.ArgumentParser(
        description="PDF Q&A System using Google Gemini API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pdf_qa_system.py -k YOUR_API_KEY -f Demo_extracted_text.txt
  python pdf_qa_system.py -k YOUR_API_KEY -f Demo_extracted_text.txt -q "What is the main topic?"
  python pdf_qa_system.py -k YOUR_API_KEY -f Demo_extracted_text.txt --summary
  python pdf_qa_system.py -k YOUR_API_KEY -f Demo_extracted_text.txt --topics
        """
    )
    
    parser.add_argument('-k', '--api-key', required=True, help='Google Gemini API key')
    parser.add_argument('-f', '--file', required=True, help='Path to extracted PDF text file')
    parser.add_argument('-q', '--question', help='Question to ask about the PDF')
    parser.add_argument('-m', '--model', default='gemini-2.0-flash', help='Gemini model to use')
    parser.add_argument('--summary', action='store_true', help='Get PDF summary')
    parser.add_argument('--topics', action='store_true', help='Get key topics')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    parser.add_argument('-c', '--context-chunks', type=int, default=3, 
                       help='Number of context chunks to use (default: 3)')
    
    args = parser.parse_args()
    
    try:
        # Initialize the Q&A system
        print("🚀 Initializing PDF Q&A System...")
        qa_system = PDFQASystem(args.api_key, args.file, args.model)
        
        if args.summary:
            print("📄 Generating PDF summary...")
            summary = qa_system.get_summary()
            print(f"\n📋 Summary:\n{summary}")
            
        elif args.topics:
            print("🏷️ Extracting key topics...")
            topics = qa_system.get_key_topics()
            print(f"\n📌 Key Topics:")
            for i, topic in enumerate(topics, 1):
                print(f"{i}. {topic}")
                
        elif args.question:
            print(f"🔍 Answering question: {args.question}")
            result = qa_system.ask_question(args.question, args.context_chunks)
            print(f"\n💡 Answer:\n{result['answer']}")
            print(f"\n📊 Used {result['context_chunks_used']} chunks out of {result['total_chunks']} total chunks")
            
        elif args.interactive:
            interactive_mode(qa_system)
            
        else:
            # Default to interactive mode
            interactive_mode(qa_system)
            
    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()