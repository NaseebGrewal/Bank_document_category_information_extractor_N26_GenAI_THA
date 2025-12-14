import os
import argparse
import re
import json
import tempfile
import time
from typing import Dict, Optional, List, Any, Tuple, Union

# Third-party libraries (ensure installed: pip install ...)
import PyPDF2
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image
# Removed spacy and dateutil
from langdetect import detect, LangDetectException # For language detection
from langdetect.detector_factory import DetectorFactory # To ensure consistent results

# --- Configuration ---
# TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe' # Example for Windows
TESSERACT_CMD = None
# POPPLER_PATH = r"C:\path\to\poppler\bin" # Example for Windows
POPPLER_PATH = None

DetectorFactory.seed = 0 # For consistent langdetect results

# Supported languages for Tesseract OCR
# Note: Language detection will still try other languages if present
SUPPORTED_LANGUAGES_OCR = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
}
TESSERACT_MULTI_LANG = "+".join(SUPPORTED_LANGUAGES_OCR.values())

# --- Setup ---
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# --- Text Extraction & Language Detection (No spaCy) ---

def ocr_pdf_page(image_input: Union[Image.Image, str], lang: str) -> Optional[str]:
    """Performs OCR on a PIL Image object OR an image file path."""
    try:
        text = pytesseract.image_to_string(image_input, lang=lang)
        return text
    except pytesseract.TesseractNotFoundError:
        print("\n--- TESSERACT ERROR ---")
        print("Tesseract is not installed or not in your PATH.")
        return None
    except Exception as e:
        print(f"Warning: Error during OCR processing: {e}")
        if "Failed loading language" in str(e):
             print(f"Warning: Tesseract language pack for '{lang}' might be missing or corrupted.")
        return ""

def detect_language(text: str) -> Optional[str]:
    """Detects language from text, returns 2-letter code or None."""
    if not text or len(text.strip()) < 50: # Need some text for detection
        print("  Warning: Text too short for reliable language detection.")
        return None
    try:
        # Use a sample for speed, but ensure it's representative if possible
        lang_code = detect(text[:2000])
        # Return the detected code, even if not in our primary list,
        # as the LLM might handle more languages.
        return lang_code
    except LangDetectException:
        print("  Warning: Could not reliably detect language.")
        return None
    except Exception as e:
        print(f"  Error during language detection: {e}")
        return None


def extract_text_detect_language(pdf_path: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts text from PDF (hybrid), detects language."""
    base_filename = os.path.basename(pdf_path)
    print(f"Processing: {base_filename}...")
    extracted_text = ""
    detected_lang = None
    use_ocr = False
    ocr_lang_to_use = TESSERACT_MULTI_LANG # Default for OCR fallback

    try:
        pdfinfo = pdfinfo_from_path(pdf_path, poppler_path=POPPLER_PATH)
        num_pages_info = pdfinfo.get('Pages', 0)
        print(f"  PDF Info: Found {num_pages_info} page(s).")
    except Exception as pdfinfo_err:
        print(f"  Warning: Could not get PDF info using Poppler/pdfinfo: {pdfinfo_err}")
        if "poppler" in str(pdfinfo_err).lower() or "pdfinfo" in str(pdfinfo_err).lower():
            print("  -> This might indicate Poppler is not installed or accessible via POPPLER_PATH.")

    # 1. Try PyPDF2
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            num_pages = len(reader.pages)
            print(f"  Attempting PyPDF2 ({num_pages} pages)...")
            for page_num in range(num_pages):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                if page_text and len(page_text.strip()) > 20:
                    extracted_text += page_text + "\n"
                else:
                    print(f"  PyPDF2 extracted minimal/no text from page {page_num + 1}. Switching to OCR.")
                    use_ocr = True
                    extracted_text = ""
                    break
            if not use_ocr and extracted_text:
                 print("  PyPDF2 successful. Detecting language...")
                 detected_lang = detect_language(extracted_text)
                 if detected_lang:
                     print(f"  Detected language (PyPDF2): {detected_lang}")
                     # Refine OCR language if detected and supported
                     if detected_lang in SUPPORTED_LANGUAGES_OCR:
                          ocr_lang_to_use = SUPPORTED_LANGUAGES_OCR[detected_lang]
                 else:
                     print("  Could not detect language (PyPDF2).")
    except Exception as e:
        print(f"  Warning: PyPDF2 error on '{base_filename}': {e}. Attempting OCR.")
        use_ocr = True
        extracted_text = ""

    # 2. Use OCR fallback
    if use_ocr:
        print(f"  Attempting OCR for {base_filename} using Tesseract lang: '{ocr_lang_to_use}'...")
        try:
            images = convert_from_path(pdf_path, poppler_path=POPPLER_PATH, dpi=200, thread_count=4)
            num_pages_ocr = len(images)
            print(f"  Converted PDF to {num_pages_ocr} in-memory images.")
            ocr_text_buffer = ""
            page_count = 0
            for i, page_image in enumerate(images):
                print(f"    - OCR on page {i + 1}...")
                try:
                    # Use NamedTemporaryFile for reliable cross-platform temp files
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as temp_image_file:
                        page_image.save(temp_image_file.name, format='PNG')
                        page_text = ocr_pdf_page(temp_image_file.name, lang=ocr_lang_to_use)
                        if page_text is None:
                            print(f"  ERROR: Processing Failed (Tesseract not found/configured).")
                            if hasattr(page_image, 'close'): page_image.close()
                            return None, None
                        ocr_text_buffer += page_text + "\n"
                        page_count += 1
                except Exception as ocr_err:
                     print(f"    - Error during OCR for page {i+1}: {ocr_err}")
                     continue
                finally:
                    if hasattr(page_image, 'close'): page_image.close()

            extracted_text = ocr_text_buffer
            if page_count > 0 and extracted_text.strip():
                print("  OCR successful. Detecting language...")
                detected_lang = detect_language(extracted_text)
                if detected_lang: print(f"  Detected language (OCR): {detected_lang}")
                else: print("  Could not detect language (OCR).")
            elif page_count == 0 and num_pages_ocr > 0:
                 print(f"  Warning: OCR attempted but failed for all pages.")
            else:
                 print(f"  Warning: OCR yielded no text.")

        except Exception as e: # Catch Poppler/pdf2image errors
            if "poppler" in str(e).lower() or "pdfinfo" in str(e).lower():
                 print("\n--- POPPLER ERROR ---")
                 print(f"Poppler Error: {e}. Check installation/PATH/POPPLER_PATH.")
            else:
                 print(f"  Error during PDF to image conversion: {e}")
            print(f"  ERROR: Processing Failed (PDF Conversion/OCR Error).")
            return None, None

    if not extracted_text or not extracted_text.strip():
        print(f"  Warning: No text could be extracted from '{base_filename}'.")
        return "", detected_lang

    print(f"  Successfully extracted text ({len(extracted_text)} chars).")
    return extracted_text.strip(), detected_lang


# --- LLM Prompt Generation ---

def generate_llm_prompt(raw_text: str, detected_language: Optional[str]) -> str:
    """Generates a detailed prompt for an LLM based on the extracted text."""

    # Define the structure for expected fields
    field_structure = {
        "general": [
            "document_id", "document_type", "document_date", "customer_name",
            "customer_id", "institution_name", "institution_address", "language"
        ],
        "investment": [
            "portfolio_id", "portfolio_value", "asset_number", "risk_profile"
        ],
        "personal_account": [
            "account_number", "account_type", "statement_period", "opening_balance",
            "closing_balance", "available_balance", "transaction_number"
        ],
        "garnishment": [
            "debtor_name", "creditor_name", "garnishment_amount", "effective_date",
            "duration", "legal_authority"
        ],
        "credit": [
            "card_number", "credit_limit", "interest_rate", "payment_due_date",
            "statement_period", "minimum_payment", "previous_balance", "new_balance"
        ]
    }

    # Convert the structure to a string format suitable for the prompt
    field_structure_str = json.dumps(field_structure, indent=4)

    # Define standardization rules clearly
    standardization_rules = """
Standardization Rules:
- Dates: Format as "dd.mm.yyyy". If the year is missing, assume the current year or the most plausible year based on context. If day or month is missing, represent as "dd.mm.yyyy" with missing parts indicated if possible, or omit if fully ambiguous.
- Names: Format as "first_name last_name". Handle middle names or initials if present. If only one name part is found, use that. For company names (like creditor/debtor), keep the full name.
- Addresses: Attempt to format as "street_name street_number, city zipcode, country". If parts are missing or structure is unclear, provide the most complete address found in a readable format.
- Monetary Amounts: Format as "amount currency_symbol" (e.g., "1234.56 €", "500.00 $"). Use a full stop (.) as the decimal separator. Ensure the correct currency symbol or code is used (e.g., €, $, £, CHF, USD, GBP).
- Language: The detected language of the document is provided as context. Use this to help interpret ambiguous fields (like date formats or decimal separators) if needed. The output language field should reflect the primary language used in the document content.
- Other Fields: Extract values as accurately as possible, maintaining their original format unless standardization is specified above (e.g., IDs, account numbers, rates).
- Missing Fields: If a field listed for a document type is not found in the text, represent its value as `null` in the JSON output.
"""

    # Construct the prompt
    prompt = f"""
Analyze the following document text, which was extracted via OCR and is estimated to be in the '{detected_language or "unknown"}' language.

Your tasks are:
1.  Determine the document type. It must be one of: {', '.join(field_structure.keys())}. If the type cannot be determined with high confidence, set `document_type` to "Unknown".
2.  Extract the relevant fields based on the determined document type. The expected fields for each type are listed below.
3.  Standardize the extracted values according to the provided rules.
4.  Output the results as a single JSON object. The JSON object should contain all the "general" fields, plus the fields specific to the determined document type. If the type is "Unknown", only include the "general" fields you can identify.

Expected Fields Structure:
```json
{field_structure_str}
```

{standardization_rules}

Document Text:
--- START OF TEXT ---
{raw_text}
--- END OF TEXT ---

Output the result as a single JSON object only:
"""
    return prompt.strip()


# --- Main Processing Function ---

def process_document(pdf_path: str) -> Dict[str, Any]:
    """
    Extracts text, detects language, generates LLM prompt.
    """
    results = {
        "file_path": pdf_path,
        "original_filename": os.path.basename(pdf_path),
        "extraction_status": "pending",
        "detected_language": None,
        "raw_text": None,
        "llm_prompt": None, # <-- NEW: Will hold the generated prompt
        "errors": []
    }

    # 1. Extract Text & Detect Language
    raw_text, detected_lang = extract_text_detect_language(pdf_path)
    results["detected_language"] = detected_lang

    if raw_text is None: # Critical error during extraction
        results["extraction_status"] = "failed (critical error)"
        results["errors"].append("Text extraction failed.")
        return results
    elif not raw_text:
        results["extraction_status"] = "completed (no text found)"
        results["errors"].append("No text could be extracted.")
        results["raw_text"] = "" # Store empty string if no text
        return results
    else:
        results["extraction_status"] = "completed"
        results["raw_text"] = raw_text # Store full raw text

    # 2. Generate LLM Prompt
    print(f"  Generating LLM prompt...")
    try:
        llm_prompt = generate_llm_prompt(raw_text, detected_lang)
        results["llm_prompt"] = llm_prompt
        print(f"  Successfully generated LLM prompt.")
    except Exception as e:
        print(f"  Error generating LLM prompt: {e}")
        results["errors"].append(f"Prompt generation error: {e}")
        # Still return raw text even if prompt generation fails
        return results

    return results


# --- Script Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from PDF documents and generate LLM prompts for structured data extraction.")
    parser.add_argument(
        "pdf_files",
        metavar="PDF_FILE",
        type=str,
        nargs='+',
        help="Path(s) to the PDF file(s) to process."
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="llm_prompts_for_extraction.jsonl", # Changed default name
        help="Output file path for results (JSON Lines format). Default: llm_prompts_for_extraction.jsonl"
    )
    parser.add_argument(
        "--include-text",
        action="store_true", # Makes it a flag, default is False
        help="Include the full raw text in the output JSONL file along with the prompt."
    )


    args = parser.parse_args()

    all_results = []
    print("--- Document Extractor & LLM Prompt Generator ---")
    print(f"Tesseract OCR languages: {TESSERACT_MULTI_LANG}")
    print(f"Output file: {args.output}")
    print(f"Include full text in output: {args.include_text}")
    print("-" * 40)

    start_time_total = time.time()
    processed_files = 0
    failed_files = 0

    for i, pdf_path in enumerate(args.pdf_files):
        print(f"\n[{i+1}/{len(args.pdf_files)}] Processing file: {pdf_path}")
        start_time_file = time.time()

        if not os.path.exists(pdf_path) or not pdf_path.lower().endswith(".pdf"):
            print(f"  Skipping invalid file: {pdf_path}")
            all_results.append({
                "file_path": pdf_path,
                "original_filename": os.path.basename(pdf_path),
                "extraction_status": "skipped (invalid path or not PDF)",
                "errors": ["Invalid file path or not a PDF document."]
            })
            failed_files += 1
            continue

        try:
            result = process_document(pdf_path)

            # Optionally remove raw_text if not requested for output file size
            if not args.include_text:
                result.pop("raw_text", None) # Remove raw_text if flag not set

            all_results.append(result)

            if "failed" in result.get("extraction_status", ""):
                 failed_files += 1
            elif result.get("extraction_status") == "completed (no text found)":
                 processed_files +=1 # Count as processed, but maybe flag?
            else:
                 processed_files +=1
        except Exception as e:
             import traceback
             print(f"  FATAL ERROR processing {pdf_path}: {e}")
             traceback.print_exc()
             all_results.append({
                "file_path": pdf_path,
                "original_filename": os.path.basename(pdf_path),
                "extraction_status": "failed (unexpected error)",
                "errors": [f"Unexpected processing error: {traceback.format_exc()}"]
            })
             failed_files += 1

        end_time_file = time.time()
        print(f"--- Finished file in {end_time_file - start_time_file:.2f} seconds ---")

    # Save results
    try:
        with open(args.output, 'w', encoding='utf-8') as f:
            for entry in all_results:
                # Ensure required fields exist before dumping
                entry.setdefault("llm_prompt", None)
                if args.include_text:
                     entry.setdefault("raw_text", None)
                json.dump(entry, f, ensure_ascii=False)
                f.write('\n')
        print(f"\nSuccessfully saved results for {len(all_results)} file(s) to {args.output}")
    except Exception as e:
        print(f"\nError saving results to {args.output}: {e}")

    end_time_total = time.time()
    print("-" * 40)
    print("Processing Summary:")
    print(f"  Total files attempted: {len(args.pdf_files)}")
    print(f"  Successfully processed (incl. no text found): {processed_files}")
    print(f"  Failed/Skipped: {failed_files}")
    print(f"  Total processing time: {end_time_total - start_time_total:.2f} seconds")
    print("-" * 40)
