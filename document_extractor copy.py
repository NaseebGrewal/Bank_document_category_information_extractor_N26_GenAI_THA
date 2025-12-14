# -*- coding: utf-8 -*-
"""
Processes PDF documents to extract text, identify language, generate prompts for a
Large Language Model (LLM), invoke the LLM API (via a placeholder function),
and store the structured results.

This script handles both text-based PDFs (using PyPDF2) and image-based PDFs
(using OCR via Tesseract and pdf2image).

Requires:
- Python 3.7+
- PyPDF2: `pip install pypdf2`
- pytesseract: `pip install pytesseract`
- pdf2image: `pip install pdf2image`
- Pillow (PIL Fork): `pip install Pillow`
- langdetect: `pip install langdetect`
- python-dotenv: `pip install python-dotenv` (for loading .env files)
- Tesseract OCR engine: Installed system-wide (https://github.com/tesseract-ocr/tesseract)
  - Ensure necessary language packs are installed (e.g., eng, deu, fra, spa, ita).
- Poppler PDF rendering library: Installed system-wide (https://poppler.freedesktop.org/)
  - Required by pdf2image.
- An LLM library (e.g., openai): `pip install openai` (if using the example)
- An LLM API Key (set via environment variable `LLM_API_KEY`).
"""

import os
import argparse
import re
import json
import tempfile
import time
import logging
import traceback
from typing import Dict, Optional, List, Any, Tuple, Union

# Third-party libraries
import PyPDF2
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image
from langdetect import detect, LangDetectException
from langdetect.detector_factory import DetectorFactory
from dotenv import load_dotenv

# --- Constants ---
DEFAULT_OUTPUT_FILENAME: str = "llm_extraction_results.jsonl"
LOG_FORMAT: str = '%(asctime)s - %(levelname)s - %(module)s - %(message)s'
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

# Status indicators
STATUS_PENDING: str = "pending"
STATUS_SKIPPED: str = "skipped"
STATUS_FAILED: str = "failed"
STATUS_COMPLETED: str = "completed"
STATUS_COMPLETED_NO_TEXT: str = "completed (no text found)"
STATUS_COMPLETED_WARN: str = "completed (with warnings)"

# Supported languages for Tesseract OCR (ISO 639-1 -> Tesseract code)
SUPPORTED_LANGUAGES_OCR: Dict[str, str] = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    # Add more languages and install corresponding Tesseract packs as needed
}
# Combined string for Tesseract multi-language detection
TESSERACT_MULTI_LANG: str = "+".join(SUPPORTED_LANGUAGES_OCR.values())

# Seed for deterministic language detection (optional)
DetectorFactory.seed = 0

# --- Logger Setup ---
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT)
logger = logging.getLogger(__name__)

# --- Configuration Loading ---
load_dotenv()  # Load variables from a .env file if it exists

# Tesseract configuration (Prioritize environment variable)
TESSERACT_CMD_ENV: Optional[str] = os.getenv("TESSERACT_CMD")
if TESSERACT_CMD_ENV:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD_ENV
    logger.info("Using Tesseract path from TESSERACT_CMD environment variable.")
else:
    # Attempt to find Tesseract in PATH (pytesseract default behavior)
    logger.info("TESSERACT_CMD environment variable not set. "
                "Attempting to find Tesseract in system PATH.")
    # No explicit 'else' needed here, pytesseract handles PATH lookup.

# Poppler configuration (Prioritize environment variable)
POPPLER_PATH_ENV: Optional[str] = os.getenv("POPPLER_PATH")
if POPPLER_PATH_ENV:
    logger.info("Using Poppler path from POPPLER_PATH environment variable.")
else:
    logger.info("POPPLER_PATH environment variable not set. "
                "pdf2image will attempt to find Poppler in system PATH.")

# LLM Configuration (CRITICAL: Securely manage your API key)
LLM_API_KEY: Optional[str] = os.getenv("LLM_API_KEY")
LLM_MODEL: str = os.getenv("LLM_MODEL", "o4-mini") # Example model, configurable via env

if not LLM_API_KEY:
    logger.warning("LLM_API_KEY environment variable not set. "
                   "LLM API calls will fail unless the library "
                   "is configured through other means (e.g., global config).")

# --- LLM API Integration Placeholder ---

def call_llm_api(prompt: str) -> Optional[Dict[str, Any]]:
    """
    Calls an external Large Language Model (LLM) API to process the prompt.

    *** PLACEHOLDER IMPLEMENTATION ***
    This function currently uses a hardcoded example simulating an OpenAI call.
    You MUST replace the placeholder logic within the 'try' block with the
    actual API call to your chosen LLM provider (e.g., OpenAI, Anthropic,
    Google Gemini, a self-hosted model).

    Ensure you have the necessary library installed (e.g., `pip install openai`)
    and that your API key (`LLM_API_KEY`) and model (`LLM_MODEL`) are correctly
    configured via environment variables or other secure means.

    Args:
        prompt: The complete prompt string to send to the LLM.

    Returns:
        A dictionary representing the parsed JSON response from the LLM.
        Returns a dictionary with an 'error' key if the API call fails,
        if the response is not valid JSON, or if required libraries are missing.
        Returns None if a non-exception failure occurs without details (should be avoided).
    """
    logger.info("Sending prompt to LLM (Placeholder Logic)...")
    llm_response_content: Optional[str] = None # Initialize

    # --- START: Replace this placeholder block with your actual LLM API call ---
    try:
        # Example using OpenAI library (requires 'pip install openai')
        from openai import OpenAI, AuthenticationError, RateLimitError, APIError

        if not LLM_API_KEY:
            raise AuthenticationError("API Key not found in environment variables.")

        client = OpenAI(api_key=LLM_API_KEY)

        logger.debug("Attempting LLM call with model: %s", LLM_MODEL)
        # Use a system message to guide the LLM towards JSON output
        messages = [
            {"role": "system", "content": """You are an expert document analysis assistant. Your task is to extract structured information from the provided text and output it *only* as a single, valid JSON object, adhering strictly to the requested format and field names. Do not include any explanations, apologies, introductory text, or markdown formatting (like ```json) outside the JSON object itself."""},
            {"role": "user", "content": prompt}
        ]

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            response_format={"type": "json_object"}, # Request JSON mode if supported
            temperature=0.1,  # Lower temperature for more deterministic output
            max_tokens=2500     # Adjust based on expected complexity
        )

        llm_response_content = response.choices[0].message.content
        logger.info("Received response from LLM.")
        logger.debug("LLM Raw Response Snippet: %s...", llm_response_content[:200] if llm_response_content else "N/A")

    except ImportError:
        logger.error("LLM library (e.g., 'openai') not installed. "
                     "Install it (`pip install openai`) and configure API key.")
        return {"error": "LLM library not installed"}
    except AuthenticationError:
        logger.error("LLM API Key is invalid or missing (check LLM_API_KEY env var).")
        return {"error": "LLM Authentication Error"}
    except RateLimitError:
        logger.error("LLM Rate limit exceeded. Please wait and try again.")
        # Consider implementing exponential backoff for production
        time.sleep(30)
        return {"error": "LLM Rate Limit Error - Retry suggested"}
    except APIError as e:
        logger.error("LLM API Error occurred: %s", e)
        return {"error": f"LLM API Error: {e}"}
    except Exception as e:
        logger.error("An unexpected error occurred during the LLM API call: %s", e)
        logger.debug(traceback.format_exc()) # Log full traceback for debugging
        return {"error": f"Unexpected LLM API error: {str(e)}"}
    # --- END: Replace this placeholder block ---

    if not llm_response_content:
         logger.error("LLM call succeeded but returned no content.")
         return {"error": "LLM returned empty response"}

    # Attempt to parse the JSON response robustly
    try:
        logger.debug("Attempting to parse LLM response as JSON...")
        # Handle potential markdown code block ```json ... ```
        match = re.search(r"```json\s*(\{.*?\})\s*```", llm_response_content, re.DOTALL)
        if match:
            json_str = match.group(1)
            logger.debug("Extracted JSON block from markdown.")
        else:
            # Assume the entire response is the JSON, strip leading/trailing whitespace
            json_str = llm_response_content.strip()
            # Basic check: must start with { and end with }
            if not (json_str.startswith('{') and json_str.endswith('}')):
                 raise json.JSONDecodeError("Response does not appear to be a JSON object.", json_str, 0)

        parsed_json = json.loads(json_str)
        logger.info("LLM response parsed successfully.")
        return parsed_json

    except json.JSONDecodeError as json_err:
        logger.error("LLM response was not valid JSON: %s", json_err)
        logger.error("LLM Raw Response Snippet causing error: %s...", llm_response_content[:500])
        return {
            "error": "Invalid JSON response from LLM",
            "raw_response_snippet": llm_response_content[:500] # Include snippet for debugging
        }
    except Exception as e:
        # Catch any other unexpected parsing errors
        logger.error("An unexpected error occurred during JSON parsing of LLM response: %s", e)
        logger.error("LLM Raw Response Snippet: %s...", llm_response_content[:500])
        logger.debug(traceback.format_exc())
        return {
             "error": f"Unexpected JSON parsing error: {str(e)}",
             "raw_response_snippet": llm_response_content[:500]
        }


# --- Text Extraction & Language Detection ---

def ocr_pdf_page(image_input: Union[Image.Image, str], lang: str) -> Optional[str]:
    """
    Performs Optical Character Recognition (OCR) on a single image.

    Args:
        image_input: A PIL Image object or the file path to an image file.
        lang: The language code(s) for Tesseract (e.g., 'eng', 'deu', 'eng+deu').

    Returns:
        The extracted text as a string, or None if a critical Tesseract error
        (like not being found) occurs. Returns an empty string if OCR yields no text
        or a non-critical error occurs.

    Raises:
        Prints warnings/errors to the log for non-critical issues.
    """
    try:
        text = pytesseract.image_to_string(image_input, lang=lang)
        logger.debug("OCR completed for one page using lang '%s'. Length: %d", lang, len(text))
        return text
    except pytesseract.TesseractNotFoundError:
        logger.error("Tesseract executable not found or not configured correctly.")
        logger.error("Ensure Tesseract is installed and TESSERACT_CMD env var is set "
                     "or Tesseract is in the system PATH.")
        return None # Critical error
    except Exception as e:
        # Catch other potential pytesseract errors
        if "Failed loading language" in str(e):
            logger.warning("Tesseract language pack for '%s' might be missing "
                           "or corrupted. OCR may be inaccurate. Error: %s", lang, e)
        else:
            logger.warning("Error during OCR processing: %s", e)
        return "" # Non-critical error, return empty string

def detect_language(text: str) -> Optional[str]:
    """
    Detects the primary language of the provided text.

    Args:
        text: The text content to analyze.

    Returns:
        The detected language code (e.g., 'en', 'de') if successful and reliable,
        otherwise None.
    """
    # Basic check: Need sufficient text for reliable detection
    min_length_for_detection = 50
    if not text or len(text.strip()) < min_length_for_detection:
        logger.warning("Text too short (%d chars) for reliable language detection.", len(text.strip()) if text else 0)
        return None

    try:
        # Analyze a reasonably sized prefix for efficiency
        lang_code = detect(text[:2000])
        logger.debug("Language detection result: %s", lang_code)
        # You might add checks here if langdetect returns unsupported codes
        return lang_code
    except LangDetectException:
        logger.warning("Could not reliably detect language (LangDetectException).")
        return None
    except Exception as e:
        # Catch any other unexpected errors during detection
        logger.error("Unexpected error during language detection: %s", e)
        logger.debug(traceback.format_exc())
        return None


def extract_text_detect_language(pdf_path: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts text from a PDF file using a hybrid approach (PyPDF2 then OCR fallback)
    and detects the language of the extracted text.

    Args:
        pdf_path: The path to the PDF file.

    Returns:
        A tuple containing:
        - The extracted text (str), or None if a critical error occurred during
          extraction (e.g., Poppler/Tesseract missing), or an empty string ""
          if no text could be extracted.
        - The detected language code (str, e.g., 'en') or None if detection failed.
    """
    base_filename = os.path.basename(pdf_path)
    logger.info("Processing PDF: %s", base_filename)
    extracted_text: Optional[str] = ""
    detected_lang: Optional[str] = None
    use_ocr: bool = False
    ocr_lang_to_use: str = TESSERACT_MULTI_LANG # Default to multi-language

    # 0. Check PDF basic info (optional but good for debugging)
    try:
        pdfinfo = pdfinfo_from_path(pdf_path, poppler_path=POPPLER_PATH_ENV)
        num_pages_info = pdfinfo.get('Pages', 0)
        logger.info("PDF Info: Found %d page(s).", num_pages_info)
    except Exception as pdfinfo_err:
        logger.warning("Could not get PDF info using Poppler/pdfinfo: %s", pdfinfo_err)
        if "poppler" in str(pdfinfo_err).lower() or "pdfinfo" in str(pdfinfo_err).lower():
            logger.warning("-> Poppler might be missing or POPPLER_PATH env var incorrect.")
        # Continue processing even if pdfinfo fails

    # 1. Attempt extraction with PyPDF2 (for text-based PDFs)
    logger.info("Attempting text extraction with PyPDF2...")
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            num_pages_pypdf = len(reader.pages)
            logger.info("PyPDF2 found %d pages.", num_pages_pypdf)
            page_texts: List[str] = []
            min_text_per_page_threshold = 20 # Characters to consider a page non-empty

            for page_num in range(num_pages_pypdf):
                try:
                    page = reader.pages[page_num]
                    page_text = page.extract_text()

                    if page_text and len(page_text.strip()) > min_text_per_page_threshold:
                        page_texts.append(page_text)
                    else:
                        # If any page yields little/no text, assume OCR is needed for the whole doc
                        logger.info("PyPDF2 extracted minimal/no text from page %d. "
                                    "Switching to OCR for the entire document.", page_num + 1)
                        use_ocr = True
                        break # Stop PyPDF2 processing for this file
                except Exception as page_err:
                    logger.warning("PyPDF2 error processing page %d: %s. Continuing...",
                                   page_num + 1, page_err)
                    # Decide if a single page error triggers OCR - here we continue PyPDF2
                    # but if the overall text is empty later, OCR will be attempted anyway.

            if not use_ocr and page_texts:
                extracted_text = "\n\n".join(page_texts) # Join pages with separator
                logger.info("PyPDF2 extraction successful (%d chars). Detecting language...", len(extracted_text))
                detected_lang = detect_language(extracted_text)
                if detected_lang:
                    logger.info("Detected language (PyPDF2): %s", detected_lang)
                    # Refine OCR language if primary language is known and supported
                    if detected_lang in SUPPORTED_LANGUAGES_OCR:
                        ocr_lang_to_use = SUPPORTED_LANGUAGES_OCR[detected_lang]
                        logger.info("Setting Tesseract language hint to: %s", ocr_lang_to_use)
                else:
                    logger.info("Could not detect language from PyPDF2 text.")
            elif not use_ocr and not page_texts:
                 logger.info("PyPDF2 processed all pages but found no significant text. Attempting OCR.")
                 use_ocr = True

    except FileNotFoundError:
         logger.error("File not found during PyPDF2 processing: %s", pdf_path)
         return None, None # Critical file error
    except PyPDF2.errors.PdfReadError as pdf_err:
        logger.warning("PyPDF2 could not read '%s': %s. Attempting OCR.", base_filename, pdf_err)
        use_ocr = True
        extracted_text = "" # Reset text if PyPDF2 failed
    except Exception as e:
        logger.warning("Unexpected error during PyPDF2 processing of '%s': %s. Attempting OCR.",
                       base_filename, e)
        logger.debug(traceback.format_exc())
        use_ocr = True
        extracted_text = "" # Reset text

    # 2. Fallback to OCR if needed
    if use_ocr:
        logger.info("Attempting OCR for '%s' using Tesseract lang: '%s'...",
                    base_filename, ocr_lang_to_use)
        ocr_text_buffer = []
        images: Optional[List[Image.Image]] = None
        try:
            # Convert PDF pages to images (requires Poppler)
            logger.debug("Converting PDF to images (requires Poppler)...")
            # Use thread_count > 1 for potential speedup on multi-core systems
            images = convert_from_path(pdf_path, poppler_path=POPPLER_PATH_ENV, dpi=200, thread_count=4)
            num_pages_ocr = len(images)
            logger.info("Converted PDF to %d in-memory images for OCR.", num_pages_ocr)

            for i, page_image in enumerate(images):
                page_num_log = i + 1
                logger.info("Performing OCR on page %d/%d...", page_num_log, num_pages_ocr)
                page_text: Optional[str] = None
                try:
                    # OCR can work directly on PIL images, avoiding temp files unless necessary
                    # For debugging or specific Tesseract configs, saving might be needed:
                    # with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as temp_image_file:
                    #     page_image.save(temp_image_file.name, format='PNG')
                    #     page_text = ocr_pdf_page(temp_image_file.name, lang=ocr_lang_to_use)
                    page_text = ocr_pdf_page(page_image, lang=ocr_lang_to_use)

                    if page_text is None:
                        # Critical Tesseract error (e.g., not found)
                        logger.error("OCR failed critically (Tesseract likely missing/misconfigured). Aborting extraction for this file.")
                        return None, detected_lang # Return None for text
                    elif page_text.strip():
                        ocr_text_buffer.append(page_text)
                        logger.debug("OCR page %d successful (%d chars).", page_num_log, len(page_text))
                    else:
                        logger.debug("OCR page %d yielded no text.", page_num_log)
                except Exception as ocr_err:
                    logger.error("Error during OCR for page %d: %s", page_num_log, ocr_err)
                    logger.debug(traceback.format_exc())
                    # Continue to next page if one page fails
                finally:
                    # Ensure PIL Image objects are closed to free memory
                    if page_image:
                        page_image.close()

            extracted_text = "\n\n".join(ocr_text_buffer) # Join pages with separator

            if extracted_text and extracted_text.strip():
                logger.info("OCR successful (%d chars total). Detecting language...", len(extracted_text))
                detected_lang = detect_language(extracted_text) # Detect language from OCR text
                if detected_lang:
                    logger.info("Detected language (OCR): %s", detected_lang)
                else:
                    logger.info("Could not detect language (OCR).")
            elif not ocr_text_buffer and num_pages_ocr > 0:
                 logger.warning("OCR attempted on %d pages but yielded no text.", num_pages_ocr)
                 extracted_text = "" # Ensure it's an empty string, not None
            else:
                 # This case might occur if Tesseract errors happened on all pages but weren't critical
                 logger.warning("OCR finished but extracted_text is empty.")
                 extracted_text = ""

        except Exception as img_conv_err:
            # Catch pdf2image/Poppler errors
            if "poppler" in str(img_conv_err).lower() or "pdfinfo" in str(img_conv_err).lower():
                logger.error("Poppler error during PDF to image conversion: %s", img_conv_err)
                logger.error("Ensure Poppler is installed and POPPLER_PATH env var is correct "
                             "or Poppler is in the system PATH.")
            else:
                logger.error("Unexpected error during PDF to image conversion: %s", img_conv_err)
            logger.debug(traceback.format_exc())
            return None, detected_lang # Critical error if conversion fails

        finally:
            # Ensure all image objects are closed even if errors occurred during iteration
             if images:
                  logger.debug("Cleaning up temporary image objects...")
                  for img in images:
                      if img: # Check if the object exists
                           try:
                               img.close()
                           except Exception as close_err:
                                # Log error during close but don't stop processing
                                logger.warning("Error closing image object: %s", close_err)
                  logger.debug("Image object cleanup finished.")


    # 3. Final check and return
    if extracted_text is None:
        # This indicates a critical upstream error was caught
        logger.error("Text extraction failed critically for '%s'.", base_filename)
        return None, detected_lang
    elif not extracted_text.strip():
        logger.warning("No text could be extracted from '%s' using available methods.", base_filename)
        return "", detected_lang # Return empty string for no text
    else:
        logger.info("Successfully extracted text (%d chars) from '%s'.", len(extracted_text), base_filename)
        return extracted_text.strip(), detected_lang


# --- LLM Prompt Generation ---

def generate_llm_prompt(raw_text: str, detected_language: Optional[str]) -> str:
    """
    Generates a detailed prompt for an LLM based on extracted text and desired structure.

    Args:
        raw_text: The raw text extracted from the document.
        detected_language: The detected language code (e.g., 'en') or None.

    Returns:
        A formatted prompt string ready to be sent to the LLM.
    """
    logger.debug("Generating LLM prompt...")

    # Define the desired output structure (can be loaded from config/schema if complex)
    # Using f-strings for multi-line strings is often cleaner than concatenation
    field_structure_str = """
        {
            "general": {
                "document_id": "Unique identifier (e.g., 'INV-123', null if none)",
                "document_type": "Type ['credit', 'garnishment', 'investment', 'personal_account', 'Unknown']",
                "document_date": "Date issued (dd.mm.yyyy, null if none)",
                "customer_name": "Account holder name ('First Last', null if none)",
                "customer_id": "Customer number (alphanumeric, null if none)",
                "institution_name": "Bank/Institution name (string, null if none)",
                "institution_address": "Institution address (string, null if none)",
                "language": "Detected language code ('en', 'de', etc., based on content)"
            },
            "investment": {
                "portfolio_id": "Portfolio identifier (alphanumeric, null if none)",
                "portfolio_value": "Total value ('1234.56 CUR', null if none)",
                "asset_number": "Count of different asset types (integer, null if none)",
                "risk_profile": "Risk assessment text (string, null if none)"
            },
            "personal_account": {
                "account_number": "Masked account number ('XXXX 1234', null if none)",
                "account_type": "Type (e.g., 'Checking', 'Savings', string, null if none)",
                "statement_period": "Period covered ('dd.mm.yyyy - dd.mm.yyyy', 'Month YYYY', null if none)",
                "opening_balance": "Start balance ('1234.56 CUR', null if none)",
                "closing_balance": "End balance ('1234.56 CUR', null if none)",
                "available_balance": "Available funds ('1234.56 CUR', null if none)",
                "transaction_number": "Number of transactions (integer, null if none)"
            },
            "garnishment": {
                "debtor_name": "Person being garnished ('First Last', null if none)",
                "creditor_name": "Entity owed to (string, null if none)",
                "garnishment_amount": "Amount ('1234.56 CUR', null if none)",
                "effective_date": "Start date (dd.mm.yyyy, null if none)",
                "duration": "Time period (string, e.g., 'Until satisfied', '6 months', null if none)",
                "legal_authority": "Authorizing entity/law (string, null if none)"
            },
            "credit": {
                "card_number": "Masked card number ('XXXX XXXX XXXX 1234', null if none)",
                "credit_limit": "Max credit ('5000.00 CUR', null if none)",
                "interest_rate": "APR ('19.99 %', null if none)",
                "payment_due_date": "Due date (dd.mm.yyyy, null if none)",
                "statement_period": "Period covered ('dd.mm.yyyy - dd.mm.yyyy', 'Month YYYY', null if none)",
                "minimum_payment": "Min amount due ('50.00 CUR', null if none)",
                "previous_balance": "Start balance ('1234.56 CUR', null if none)",
                "new_balance": "End balance ('1234.56 CUR', null if none)"
            }
        }
    """

    # Descriptions and Rules (can be externalized if very long)
    # Ensure clarity and enforce JSON-only output instructions strongly.
    prompt_template = f"""
Objective: Analyze the following document text and extract structured information into a single, valid JSON object.

**CRITICAL INSTRUCTION: Your *entire* response MUST be a single, valid JSON object. Do not include any text, explanations, apologies, or markdown formatting (like ```json) before or after the JSON object itself.**

Analysis Steps:
1. Determine the `document_type` from the text. It must be one of ["credit", "garnishment", "investment", "personal_account", "Unknown"].
2. Extract all fields listed under the "general" category in the 'Expected JSON Structure'.
3. Based *only* on the determined `document_type`, extract all fields listed under that *specific* type (e.g., if type is "credit", extract fields from "credit"). Do *not* include keys from other document types.
4. Apply the 'Formatting and Standardization Rules' strictly to format the extracted values.
5. **Mandatory Fields:** For the identified `document_type`, ALL fields listed under "general" AND under that specific type's category in the 'Expected JSON Structure' MUST be present in your JSON output. If a field's value cannot be found in the text, use `null` as the value for that key. DO NOT OMIT any required keys.

Expected JSON Structure (Illustrative field descriptions, use actual extracted values):
```json
{field_structure_str}

Formatting and Standardization Rules:

document_type: MUST be one of ["credit", "garnishment", "investment", "personal_account", "Unknown"]. Base this on the overall content. Use "Unknown" if unsure or mixed.
language: Set based on the primary language identified in the text (e.g., "en", "de", "fr", "es", "it"). Use the context: '{detected_language or "detection failed"}'.
Dates (document_date, effective_date, payment_due_date): Format strictly as "dd.mm.yyyy". If ambiguous or partial, represent as found or use null.
Names (customer_name, debtor_name, creditor_name): Format as "First Last" or full company name. If only one part found, use that. Use null if not found.
Addresses (institution_address): Extract the most complete address found as a single string. Use null if not found.
Monetary Amounts (portfolio_value, balances, amounts, limits, payments): Format strictly as "AMOUNT CURRENCY" (e.g., "1234.56 €", "500.00 $", "100.00 GBP"). Use '.' as decimal separator, always include two decimal places. Extract currency symbol/code (€, $, £, CHF, USD, EUR) from text. If none found, use "AMOUNT [CURRENCY?]". Use null if no amount found.
IDs (document_id, customer_id, portfolio_id, account_number, card_number): Extract alphanumeric/masked values exactly as found. Use null if not found.
Numbers (asset_number, transaction_number): Extract as integer. Use null if not found.
Percentages (interest_rate): Format as "VALUE %" (e.g., "19.99 %"). Use null if not found.
Periods (statement_period): Format clearly (e.g., "01.04.2023 - 30.04.2023", "April 2023"). Use null if not found.
Other Text Fields (account_type, risk_profile, duration, legal_authority): Extract relevant text accurately. Use null if not found.
null Usage: CRITICAL - If any required field (general + specific type) is absent in the text, include its key with the value null.
Document Text (Language Context: '{detected_language or "detection failed"}'):
--- START OF TEXT ---
{raw_text}
--- END OF TEXT ---
Final Output Reminder: Respond ONLY with the single, valid JSON object containing the extracted and standardized data, including null for missing fields.
"""
    logger.info("LLM prompt generated successfully.")
    return prompt_template.strip()


# --- Main Processing Function ---
def process_document(pdf_path: str) -> Dict[str, Any]:
    """
    Orchestrates the processing of a single PDF document.

    Steps include:
    1. Extracting text (PyPDF2/OCR).
    2. Detecting language.
    3. Generating an LLM prompt.
    4. Calling the LLM API (placeholder).
    5. Returning structured results including status and any errors.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A dictionary containing the processing results:
        - `file_path`: Input PDF path.
        - `original_filename`: Basename of the input file.
        - `processing_status`: Overall status (e.g., 'completed', 'failed').
        - `detected_language`: Detected language code or None.
        - `raw_text`: Extracted text (optional based on script args).
        - `llm_prompt`: Generated LLM prompt (optional based on script args).
        - `llm_response`: Parsed JSON response from LLM or an error dictionary.
        - `errors`: A list of error messages encountered during processing.
    """
    start_time = time.time()
    base_filename = os.path.basename(pdf_path)
    logger.info("Starting processing for: %s", base_filename)

    # Initialize results dictionary
    results: Dict[str, Any] = {
        "file_path": pdf_path,
        "original_filename": base_filename,
        "processing_status": STATUS_PENDING,
        "detected_language": None,
        "raw_text": None,
        "llm_prompt": None,
        "llm_response": None,
        "errors": [],
    }

    # 1. Extract Text & Detect Language
    try:
        raw_text, detected_lang = extract_text_detect_language(pdf_path)
        results["detected_language"] = detected_lang

        if raw_text is None:
            # Critical extraction failure (e.g., Tesseract/Poppler missing)
            logger.error("Critical text extraction failure for %s.", base_filename)
            results["processing_status"] = f"{STATUS_FAILED} (critical extraction error)"
            results["errors"].append("Text extraction failed critically.")
            return results # Cannot proceed
        elif not raw_text:
            # Successfully processed, but no text found
            logger.warning("No text could be extracted from %s.", base_filename)
            results["processing_status"] = STATUS_COMPLETED_NO_TEXT
            results["errors"].append("No text content found in the document.")
            results["raw_text"] = ""
            # Return early, as no text means no LLM call needed
            return results
        else:
            # Text extracted successfully
            results["processing_status"] = STATUS_COMPLETED # Initial status
            results["raw_text"] = raw_text
            logger.info("Text extraction completed for %s.", base_filename)

    except Exception as extract_err:
        # Catch any unexpected error from the extraction function itself
        logger.error("Unexpected error during text extraction wrapper for %s: %s", base_filename, extract_err)
        logger.debug(traceback.format_exc())
        results["processing_status"] = f"{STATUS_FAILED} (unexpected extraction error)"
        results["errors"].append(f"Unexpected text extraction error: {extract_err}")
        return results # Cannot proceed

    # 2. Generate LLM Prompt
    try:
        logger.info("Generating LLM prompt for %s...", base_filename)
        llm_prompt = generate_llm_prompt(results["raw_text"], results["detected_language"])
        results["llm_prompt"] = llm_prompt
        logger.info("LLM prompt generation completed for %s.", base_filename)
    except Exception as prompt_err:
        logger.error("Error generating LLM prompt for %s: %s", base_filename, prompt_err)
        logger.debug(traceback.format_exc())
        results["processing_status"] = f"{STATUS_FAILED} (prompt generation error)"
        results["errors"].append(f"Prompt generation error: {prompt_err}")
        return results # Cannot proceed without prompt

    # 3. Call LLM API (Using Placeholder)
    try:
        logger.info("Calling LLM API (placeholder) for %s...", base_filename)
        llm_response_json = call_llm_api(llm_prompt)
        results["llm_response"] = llm_response_json # Store parsed JSON or error dict

        if isinstance(llm_response_json, dict) and "error" in llm_response_json:
            error_msg = llm_response_json.get("error", "Unknown LLM API Error")
            logger.error("LLM API call failed for %s: %s", base_filename, error_msg)
            results["errors"].append(f"LLM API Call Error: {error_msg}")
            results["processing_status"] = f"{STATUS_FAILED} (LLM API error)"
        elif llm_response_json is None:
            logger.error("LLM API call returned None for %s.", base_filename)
            results["errors"].append("LLM API Call Error: No response or unexpected return.")
            results["processing_status"] = f"{STATUS_FAILED} (LLM API error)"
        else:
            logger.info("LLM processing step completed for %s.", base_filename)
            # Basic validation: Check if it's a dict and has the 'general' key
            if not isinstance(llm_response_json, dict) or "general" not in llm_response_json:
                logger.warning("LLM response for %s may not be in the expected structure "
                            "(missing 'general' key or not a dictionary).", base_filename)
                results["errors"].append("LLM response structure validation failed (basic check).")
                # Mark status as completed but with warnings
                if results["processing_status"] == STATUS_COMPLETED: # Avoid overwriting failure status
                    results["processing_status"] = STATUS_COMPLETED_WARN
            else:
                logger.info("LLM response structure seems valid (basic check passed).")
                # Status remains 'completed' if no prior issues

    except Exception as llm_call_err:
        logger.error("Unexpected error during LLM API call wrapper for %s: %s", base_filename, llm_call_err)
        logger.debug(traceback.format_exc())
        results["processing_status"] = f"{STATUS_FAILED} (unexpected LLM call error)"
        results["errors"].append(f"Unexpected LLM API call error: {llm_call_err}")

    end_time = time.time()
    logger.info("Finished processing %s in %.2f seconds. Status: %s",
                base_filename, end_time - start_time, results["processing_status"])
    return results

# --- Script Entry Point ---
def main():
    """Parses command-line arguments and processes PDF documents."""

    parser = argparse.ArgumentParser(
        description="""Process PDF documents: Extract text (PyPDF2/OCR), detect language,
                    generate LLM prompt, call LLM (placeholder), and save structured results.""",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter # Show default values in help
    )
    parser.add_argument(
        "pdf_files",
        metavar="PDF_FILE",
        type=str,
        nargs='+', # Require at least one PDF file
        help="Path(s) to the PDF file(s) to process."
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=DEFAULT_OUTPUT_FILENAME,
        help="Output file path for results (JSON Lines format)."
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Include the full raw extracted text in the output JSONL file."
    )
    parser.add_argument(
        "--include-prompt",
        action="store_true",
        help="Include the full LLM prompt in the output JSONL file."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug level logging for more detailed output."
    )

    args = parser.parse_args()

    # Adjust log level if debug flag is set
    if args.debug:
        logger.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG) # Set root logger level too if needed
        logger.debug("Debug logging enabled.")

    # Log configuration details
    logger.info("--- Document Extractor & LLM Processor ---")
    logger.info("Tesseract OCR Languages configured: %s", TESSERACT_MULTI_LANG)
    logger.info("Using Tesseract Command: %s", pytesseract.pytesseract.tesseract_cmd or "Not explicitly set (using PATH)")
    logger.info("Using Poppler Path: %s", POPPLER_PATH_ENV or "Not explicitly set (using PATH)")
    logger.info("Using LLM Model: %s", LLM_MODEL)
    logger.info("Output file: %s", args.output)
    logger.info("Include full text in output: %s", args.include_text)
    logger.info("Include full prompt in output: %s", args.include_prompt)
    logger.info("-" * 40)

    all_results: List[Dict[str, Any]] = []
    start_time_total = time.time()
    processed_count = 0
    failed_count = 0
    skipped_count = 0
    no_text_count = 0
    warning_count = 0

    total_files = len(args.pdf_files)
    for i, pdf_path in enumerate(args.pdf_files):
        logger.info("=" * 40)
        logger.info("[%d/%d] Processing file: %s", i + 1, total_files, pdf_path)

        # Basic validation before processing
        if not os.path.exists(pdf_path):
            logger.error("File not found: %s. Skipping.", pdf_path)
            result = {
                "file_path": pdf_path, "original_filename": os.path.basename(pdf_path),
                "processing_status": f"{STATUS_SKIPPED} (file not found)",
                "errors": ["File path does not exist."]
            }
            skipped_count += 1
        elif not pdf_path.lower().endswith(".pdf"):
            logger.warning("File does not have a .pdf extension: %s. Skipping.", pdf_path)
            result = {
                "file_path": pdf_path, "original_filename": os.path.basename(pdf_path),
                "processing_status": f"{STATUS_SKIPPED} (not a .pdf file)",
                "errors": ["File does not end with .pdf extension."]
            }
            skipped_count += 1
        else:
            # Process the valid PDF file
            try:
                result = process_document(pdf_path)

                # Update counters based on status
                status = result.get("processing_status", STATUS_FAILED)
                if STATUS_FAILED in status:
                    failed_count += 1
                elif status == STATUS_COMPLETED_NO_TEXT:
                    no_text_count += 1
                    processed_count += 1 # Still counts as processed
                elif status == STATUS_COMPLETED_WARN:
                    warning_count += 1
                    processed_count += 1
                elif status == STATUS_COMPLETED:
                    processed_count += 1
                else: # Should not happen if statuses are handled correctly
                    logger.error("Unknown processing status '%s' for file %s", status, pdf_path)
                    failed_count += 1


            except Exception as e:
                # Catch fatal errors during the main processing call for a file
                logger.critical("FATAL ERROR processing %s: %s", pdf_path, e)
                logger.critical(traceback.format_exc())
                result = {
                    "file_path": pdf_path, "original_filename": os.path.basename(pdf_path),
                    "processing_status": f"{STATUS_FAILED} (unexpected runtime error)",
                    "errors": [f"Unexpected processing error: {traceback.format_exc()}"]
                }
                failed_count += 1

        # Conditionally remove large fields from the final result object
        if not args.include_text:
            result.pop("raw_text", None)
        if not args.include_prompt:
            result.pop("llm_prompt", None)

        # Ensure essential keys exist before adding to results
        result.setdefault("llm_response", None)
        result.setdefault("errors", [])
        result.setdefault("detected_language", None)

        all_results.append(result)


    # Save results to JSON Lines file
    logger.info("=" * 40)
    logger.info("Saving results to: %s", args.output)
    try:
        with open(args.output, 'w', encoding='utf-8') as f:
            for entry in all_results:
                try:
                    json.dump(entry, f, ensure_ascii=False)
                    f.write('\n')
                except TypeError as json_err:
                    logger.error("Failed to serialize result for '%s' to JSON: %s",
                                entry.get("original_filename", "Unknown file"), json_err)
                    # Optionally write a placeholder error line
                    error_entry = {
                        "file_path": entry.get("file_path"),
                        "original_filename": entry.get("original_filename"),
                        "processing_status": f"{STATUS_FAILED} (JSON serialization error)",
                        "errors": entry.get("errors", []) + [f"JSON Serialization Error: {json_err}"]
                    }
                    json.dump(error_entry, f, ensure_ascii=False)
                    f.write('\n')

        logger.info("Successfully saved results for %d file(s) to %s", len(all_results), args.output)
    except IOError as e:
        logger.critical("Error writing output file %s: %s", args.output, e)
    except Exception as e:
        logger.critical("Unexpected error saving results to %s: %s", args.output, e)
        logger.critical(traceback.format_exc())


    # Final Summary
    end_time_total = time.time()
    logger.info("-" * 40)
    logger.info("Processing Summary:")
    logger.info("  Total files attempted: %d", total_files)
    logger.info("  Successfully processed: %d", processed_count)
    logger.info("    (Includes %d completed with warnings)", warning_count)
    logger.info("    (Includes %d completed with no text found)", no_text_count)
    logger.info("  Skipped files: %d", skipped_count)
    logger.info("  Failed files: %d", failed_count)
    logger.info("  Total processing time: %.2f seconds", end_time_total - start_time_total)
    logger.info("-" * 40)
    logger.warning("IMPORTANT: The 'call_llm_api' function contains placeholder logic.")
    logger.warning("Replace it with your actual LLM API implementation and ensure API keys are secure.")
    logger.info("Script finished.")

if __name__ == "__main__":
    # Ensure the script runs only when executed directly, not when imported
    # This is a common Python convention to allow for module reusability
    # and to prevent code from running on import.
    main()


