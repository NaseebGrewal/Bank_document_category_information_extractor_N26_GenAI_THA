"""
document_extractor5_api.py

This extends your existing document_extractor5.py logic with a FastAPI upload endpoint.
"""

import os
import json
import re
import time
import tempfile
from typing import List, Dict, Any, Optional, Tuple, Union

import PyPDF2
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image
from langdetect import detect, LangDetectException
from langdetect.detector_factory import DetectorFactory

import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse

from os import getenv

load_dotenv(find_dotenv())
DetectorFactory.seed = 0

# --- Configuration from your script ---

TESSERACT_CMD       = os.getenv("TESSERACT_CMD", None)
POPPLER_PATH       = os.getenv("POPPLER_PATH", None)
SUPPORTED_LANGUAGES_OCR = {"en":"eng","de":"deu","fr":"fra","es":"spa","it":"ita"}
TESSERACT_MULTI_LANG    = "+".join(SUPPORTED_LANGUAGES_OCR.values())

if TESSERACT_CMD:
    pytesseract.tesseract_cmd = TESSERACT_CMD

app = FastAPI(title="PDF Extractor & LLM Processor")

#  Helper Functions ---


# --- LLM API Call Function ---
def call_llm_api(prompt: str) -> Optional[Dict[str, Any]]:
    """
    Placeholder function to call an external LLM API.
    Replace this with your actual API call logic.

    Args:
        prompt: The prompt string to send to the LLM.

    Returns:
        A dictionary representing the parsed JSON response from the LLM,
        or None if the call fails or returns invalid JSON.
    """
    print("    - Sending prompt to LLM (Placeholder)...")
    # --- START: Replace this placeholder block ---
    try:
        API_KEY = getenv('OPENAI_API_KEY')              
        client = OpenAI(api_key=API_KEY)
        messages = [{"role": "system", "content": """You are a help AI assistant and an expert in following user instructions. You must return a valid json response."""},{"role": "user", "content": prompt}]
        response = client.chat.completions.create(
                # model="gpt-4o-mini-search-preview",
                # model="o4-mini",
                model="gpt-4.1-mini",
                messages=messages
        )
        
        text = response.choices[0].message.content
        # --- Placeholder Response ---
        placeholder_json_string = json.dumps({
            "comment": "This is a placeholder response. Replace call_llm_api function with your actual LLM API call.",
            "prompt_received_length": len(prompt),
            "general": {
                "document_id": "PLACEHOLDER_ID",
                "document_type": "Unknown",
                "document_date": None,
                "customer_name": None,
                "customer_id": None,
                "institution_name": None,
                "institution_address": None,
                "language": None
            }
        })
        llm_response_content = text
        # --- End Placeholder Response ---


        print("    - Received response from LLM (Placeholder). Parsing JSON...")
        print(f"LLM Response: {llm_response_content}...") # Log snippet
        print("LLM Response End. ---------------------------------------------")
        # Attempt to parse the JSON response
        # Sometimes the LLM might still wrap the JSON in markdown ```json ... ```
        match = re.search(r"```json\s*(\{.*?\})\s*```", llm_response_content, re.DOTALL)
        if match:
            json_str = match.group(1)
            print("    - Extracted JSON block from markdown.")
        else:
            json_str = llm_response_content.strip() # Assume it's just the JSON

        parsed_json = json.loads(json_str)
        print("    - JSON parsed successfully (Placeholder).")
        return parsed_json

    except ImportError:
        print("    - ERROR: LLM library (e.g., 'openai') not installed.")
        print("      Install it via 'pip install openai' and configure API key.")
        return {"error": "LLM library not installed"}
    except openai.AuthenticationError:
        print("    - ERROR: OpenAI API Key is invalid or missing.")
        return {"error": "OpenAI Authentication Error"}
    except openai.RateLimitError:
        print("    - ERROR: OpenAI Rate limit exceeded. Please wait and try again.")
        time.sleep(20) # Simple wait
        return {"error": "OpenAI Rate Limit Error"}
    except openai.APIError as e:
        print(f"    - ERROR: OpenAI API Error: {e}")
        return {"error": f"OpenAI API Error: {e}"}
    except json.JSONDecodeError as json_err:
        print(f"    - ERROR: LLM response was not valid JSON: {json_err}")
        print(f"      LLM Raw Response: {llm_response_content[:500]}...") # Log snippet
        return {"error": "Invalid JSON response from LLM", "raw_response_snippet": llm_response_content[:500]}
    except Exception as e:
        print(f"    - ERROR: An unexpected error occurred during the LLM API call: {e}")
        # import traceback
        # traceback.print_exc() # Uncomment for detailed traceback
        return {"error": f"Unexpected LLM API error: {e}"}
    # --- END: Replace this placeholder block ---


# --- Text Extraction & Language Detection ---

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
    if not text or len(text.strip()) < 50:
        print("  Warning: Text too short for reliable language detection.")
        return None
    try:
        lang_code = detect(text[:2000])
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
    ocr_lang_to_use = TESSERACT_MULTI_LANG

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

    # Field structure definition remains the same
    field_structure = {
        "general": ["document_id", "document_type", "document_date", "customer_name", "customer_id", "institution_name", "institution_address", "language"],
        "investment": ["portfolio_id", "portfolio_value", "asset_number", "risk_profile"],
        "personal_account": ["account_number", "account_type", "statement_period", "opening_balance", "closing_balance", "available_balance", "transaction_number"],
        "garnishment": ["debtor_name", "creditor_name", "garnishment_amount", "effective_date", "duration", "legal_authority"],
        "credit": ["card_number", "credit_limit", "interest_rate", "payment_due_date", "statement_period", "minimum_payment", "previous_balance", "new_balance"]
    }
    # Convert structure to string for the prompt
    field_structure_str = json.dumps(field_structure, indent=4)

    # Field descriptions provided by the user
    field_descriptions = """
Field Descriptions:
- document_id: Unique identifier for the document (if found, otherwise null).
- document_type: Type of document, must be one of ["credit", "garnishment", "investment", "personal_account", "Unknown"].
- document_date: Date the document was issued.
- customer_name: Name of the account holder/customer.
- customer_id: Customer identification number (if found, otherwise null).
- institution_name: Name of the financial institution.
- institution_address: Address of the financial institution.
- language: Primary language of the document content (e.g., "en", "de", "fr", "es", "it").
- portfolio_id: Unique identifier for the investment portfolio.
- portfolio_value: Current total value of all investments in the portfolio.
- asset_number: Number of different asset types of the portfolio.
- risk_profile: Assessment of the portfolio's risk level.
- account_number: Partially masked bank account number.
- account_type: Type of account (checking, savings, etc.).
- statement_period: Time period covered by the account statement (e.g., "dd.mm.yyyy - dd.mm.yyyy" or month/year).
- opening_balance: Account balance at the beginning of the statement period.
- closing_balance: Account balance at the end of the statement period.
- available_balance: Funds available for immediate withdrawal or use.
- transaction_number: Number of financial activities affecting the account during the statement period.
- debtor_name: Name of the individual whose assets are being garnished.
- creditor_name: Name of the entity (person/organization) to whom the debt is owed.
- garnishment_amount: Amount of money to be garnished.
- effective_date: Date when the garnishment takes effect.
- duration: Time period for which the garnishment remains active.
- legal_authority: Legal basis or jurisdiction authorizing the garnishment.
- card_number: Partially masked credit card number.
- credit_limit: Maximum amount of credit extended to the customer.
- interest_rate: Annual percentage rate applied to outstanding balances (e.g., "19.99 %").
- payment_due_date: Date by which payment must be received.
- statement_period: Time period covered by the credit statement (e.g., "dd.mm.yyyy - dd.mm.yyyy" or month/year).
- minimum_payment: Smallest amount that must be paid to maintain account in good standing.
- previous_balance: Account balance at the beginning of the statement period.
- new_balance: Account balance at the end of the statement period.
"""

    # Standardization rules with emphasis on JSON output
    standardization_rules = """
Standardization Rules:
- Dates (document_date, effective_date, payment_due_date): Format strictly as "dd.mm.yyyy". If year/month/day is ambiguous or missing, use your best judgment based on context or represent missing parts clearly if possible (e.g., "dd.mm.2023"), otherwise return null.
- Names (customer_name, debtor_name, creditor_name): Format as "first_name last_name". Include middle names/initials if present. For company names, return the full extracted name. If only one name part is found, return that part.
- Addresses (institution_address): Attempt to format as "street_name street_number, city zipcode, country". If the exact structure isn't clear, provide the most complete address found as a single string, ensuring readability.
- Monetary Amounts (portfolio_value, opening_balance, closing_balance, available_balance, garnishment_amount, minimum_payment, previous_balance, new_balance): Format strictly as "amount currency_symbol" (e.g., "1234.56 €", "500.00 $"). Use a full stop (.) as the decimal separator. Include exactly two decimal places unless the original value clearly indicates otherwise (e.g., integer amounts can be "500.00"). Use the correct currency symbol (€, $, £, CHF) or code (USD, EUR, GBP) found in the text. If no currency is found, use "[CURRENCY?]".
- Language: The detected language context is '{detected_language or "unknown"}'. The output `language` field should be the primary language code identified from the document text (e.g., "en", "de", "fr", "es", "it").
- IDs (document_id, customer_id, portfolio_id, account_number, card_number, asset_number, transaction_number): Extract as found in the text. These are typically alphanumeric. Masked numbers (like account/card numbers) should be extracted as they appear (e.g., "XXXX XXXX XXXX 1234").
- Other Fields (account_type, statement_period, risk_profile, duration, legal_authority, credit_limit, interest_rate): Extract the relevant text as accurately as possible. Format `interest_rate` like "19.99 %". Format `statement_period` clearly (e.g., "01.04.2023 - 30.04.2023" or "April 2023").
- Missing Fields: CRITICAL - If a field listed in the structure for the determined `document_type` is NOT found in the text, you MUST include the field key in the JSON output with a value of `null`. Do not omit the field key.
"""

    # Construct the prompt with stronger JSON enforcement
    prompt = f"""
Objective: Analyze the document text below and extract structured information according to the specified format and rules.

**CRITICAL INSTRUCTION: Your entire response MUST be a single, valid JSON object. Do not include any text, explanations, apologies, or markdown formatting (like ```json) before or after the JSON object.**

Analysis Steps:
1.  Identify the `document_type`. Must be one of: {', '.join(field_structure.keys())} or "Unknown".
2.  Extract all fields listed under "general" in the 'Expected JSON Structure'.
3.  Based on the identified `document_type`, extract all fields listed under that specific type in the 'Expected JSON Structure'.
4.  Apply the 'Standardization Rules' to format the extracted values.
5.  If any required field (from 'general' or the specific document type section) cannot be found in the text, include its key in the JSON response with a value of `null`.

Expected JSON Structure:
```json
{field_structure_str}
```

{field_descriptions}

{standardization_rules}

Document Text (Language Context: '{detected_language or "unknown"}'):
--- START OF TEXT ---
{raw_text}
--- END OF TEXT ---

**Final Output Reminder: Respond ONLY with the single, valid JSON object containing the extracted and standardized data.**
"""
    return prompt.strip()


# --- Main Processing Function ---

def process_document(pdf_path: str) -> Dict[str, Any]:
    """
    Extracts text, detects language, generates LLM prompt, calls LLM (placeholder).
    """
    results = {
        "file_path": pdf_path,
        "original_filename": os.path.basename(pdf_path),
        "extraction_status": "pending",
        "detected_language": None,
        "raw_text": None,
        "llm_prompt": None,
        "llm_response": None, # Will hold the LLM's JSON response (or error)
        "errors": []
    }

    # 1. Extract Text & Detect Language
    raw_text, detected_lang = extract_text_detect_language(pdf_path)
    results["detected_language"] = detected_lang

    if raw_text is None:
        results["extraction_status"] = "failed (critical error)"
        results["errors"].append("Text extraction failed.")
        return results
    elif not raw_text:
        results["extraction_status"] = "completed (no text found)"
        results["errors"].append("No text could be extracted.")
        results["raw_text"] = ""
        return results
    else:
        results["extraction_status"] = "completed"
        results["raw_text"] = raw_text

    # 2. Generate LLM Prompt
    print(f"  Generating LLM prompt...")
    try:
        llm_prompt = generate_llm_prompt(raw_text, detected_lang)
        results["llm_prompt"] = llm_prompt
        print(f"  Successfully generated LLM prompt.")
    except Exception as e:
        print(f"  Error generating LLM prompt: {e}")
        results["errors"].append(f"Prompt generation error: {e}")
        return results # Return results so far

    # 3. Call LLM API (Placeholder)
    llm_response_json = call_llm_api(llm_prompt)
    results["llm_response"] = llm_response_json # Store the parsed JSON or error dict

    if isinstance(llm_response_json, dict) and "error" in llm_response_json:
        results["errors"].append(f"LLM API Call Error: {llm_response_json['error']}")
        results["extraction_status"] = "failed (LLM API error)"
    elif llm_response_json is None:
        results["errors"].append("LLM API Call Error: No response received (check placeholder function).")
        results["extraction_status"] = "failed (LLM API error)"
    else:
        print("  LLM processing step completed (Placeholder).")
         # You could add validation here: check if 'general' key exists, etc.
        if not isinstance(llm_response_json, dict) or "general" not in llm_response_json:
            print("    - Warning: LLM response might not be in the expected structure.")
            results["errors"].append("LLM response structure validation failed (basic check).")
            results["extraction_status"] = "completed (LLM response validation warning)"


    return results


# --- FastAPI endpoint ---

@app.post("/extract/", response_class=JSONResponse)
async def extract_pdfs(files: List[UploadFile] = File(...)) -> Any:
    """
    Accept one or more PDF uploads, run your process_document
    pipeline on each, and return a list of results.
    """
    results = []
    for upload in files:
        if not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Invalid file type: {upload.filename}")

        # Save to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(await upload.read())
            tmp_path = tmp.name

        try:
            # Run your existing processing
            result = process_document(tmp_path)
            # Optionally remove raw_text / llm_prompt if you don't want them returned
            result.pop("raw_text",   None)
            result.pop("llm_prompt", None)
            results.append(result)
        except Exception as e:
            results.append({
                "file_path": upload.filename,
                "original_filename": upload.filename,
                "extraction_status": "failed (exception)",
                "errors": [str(e)]
            })
        finally:
            os.remove(tmp_path)

    return {"count": len(results), "results": results}


@app.get("/extract/", response_class=HTMLResponse)
async def extract_form():
    return """
    <html>
      <head><title>Upload PDFs</title></head>
      <body>
        <h2>Upload PDF(s) for Extraction</h2>
        <form action="/extract/" enctype="multipart/form-data" method="post">
          <input name="files" type="file" multiple>
          <button type="submit">Upload & Process</button>
        </form>
      </body>
    </html>
    """

# --- Optional: keep CLI fallback for backward compatibility ---

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process PDFs from local paths (or run 'uvicorn document_extractor5_api:app')"
    )
    parser.add_argument(
        "pdfs", nargs="+", help="One or more PDF file paths to process"
    )
    parser.add_argument(
        "--output", "-o", default="llm_extraction_results.jsonl",
        help="JSONL file to write results to"
    )
    args = parser.parse_args()

    all_results = []
    for path in args.pdfs:
        if not os.path.isfile(path) or not path.lower().endswith(".pdf"):
            print(f"Skipping invalid file: {path}")
            continue
        print(f"Processing {path}...")
        res = process_document(path)
        # remove raw text/prompt if desired
        res.pop("raw_text", None)
        res.pop("llm_prompt", None)
        all_results.append(res)

    with open(args.output, "w", encoding="utf-8") as f:
        for entry in all_results:
            json.dump(entry, f, ensure_ascii=False)
            f.write("\n")
    print(f"Wrote {len(all_results)} entries to {args.output}")
