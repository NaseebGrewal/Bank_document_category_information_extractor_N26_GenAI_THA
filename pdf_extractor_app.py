import os
import streamlit as st
import PyPDF2
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import tempfile # To handle temporary files for uploaded PDFs
from typing import Optional

# --- Configuration ---
# Set these paths if Tesseract or Poppler are not in your system's PATH
# TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe' # Example for Windows
TESSERACT_CMD = None # Set to None to use system PATH
# POPPLER_PATH = r"C:\path\to\poppler\bin" # Example for Windows
POPPLER_PATH = None # Set to None to use system PATH

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# --- Helper Functions (Adapted from previous script) ---

def ocr_pdf_page(page_image: Image, lang: str = 'eng') -> Optional[str]:
    """Performs OCR on a single PIL Image object."""
    try:
        text = pytesseract.image_to_string(page_image, lang=lang)
        return text
    except pytesseract.TesseractNotFoundError:
        st.error(
            "Tesseract Error: Tesseract is not installed or not in your PATH. "
            "Please install Tesseract OCR engine and ensure it's accessible. "
            "You might need to set TESSERACT_CMD in the script.",
            icon="🚨"
        )
        return None # Signal critical error
    except Exception as e:
        st.warning(f"Warning: Error during OCR processing for a page: {e}", icon="⚠️")
        return "" # Non-critical error for a single page

def extract_text_from_pdf_hybrid(pdf_path: str, lang: str = 'eng', progress_bar=None, file_index=0, total_files=1) -> Optional[str]:
    """
    Extracts text from a PDF file using PyPDF2 first, falling back to OCR if needed.
    Modified for Streamlit display.

    Args:
        pdf_path: The path to the PDF file (temporary path for uploaded files).
        lang: The language code for Tesseract OCR.
        progress_bar: Streamlit progress bar object (optional).
        file_index: Current file number being processed (for progress).
        total_files: Total number of files uploaded (for progress).


    Returns:
        A string containing the extracted text, or None if a critical error occurs.
    """
    base_filename = os.path.basename(pdf_path) # Get original filename if possible, else temp name
    status_placeholder = st.empty() # Placeholder for status messages for this file
    status_placeholder.info(f"Processing: {base_filename}...", icon="⏳")

    extracted_text = ""
    use_ocr = False

    # 1. Try PyPDF2 first
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            num_pages = len(reader.pages)
            status_placeholder.info(f"Processing: {base_filename} (PyPDF2, {num_pages} pages)...", icon="📄")

            for page_num in range(num_pages):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                if page_text and len(page_text.strip()) > 10:
                    extracted_text += page_text + "\n"
                else:
                    status_placeholder.info(f"Processing: {base_filename} (PyPDF2 found no text, switching to OCR)...", icon="➡️")
                    use_ocr = True
                    extracted_text = ""
                    break

    except PyPDF2.errors.PdfReadError as e:
        st.warning(f"Warning: PyPDF2 failed to read '{base_filename}': {e}. Attempting OCR.", icon="⚠️")
        use_ocr = True
        extracted_text = ""
    except Exception as e:
        st.warning(f"Warning: Unexpected PyPDF2 error on '{base_filename}': {e}. Attempting OCR.", icon="⚠️")
        use_ocr = True
        extracted_text = ""

    # 2. Use OCR as fallback
    if use_ocr:
        status_placeholder.info(f"Processing: {base_filename} (Attempting OCR)...", icon="👁️")
        try:
            images = convert_from_path(pdf_path, poppler_path=POPPLER_PATH, dpi=200) # Use DPI 200 for decent quality
            num_pages_ocr = len(images)
            status_placeholder.info(f"Processing: {base_filename} (OCR, {num_pages_ocr} pages)...", icon="👁️")

            page_count = 0
            for i, page_image in enumerate(images):
                page_count += 1
                # Update progress within OCR loop if desired, though might be slow
                # status_placeholder.info(f"Processing: {base_filename} (OCR page {i + 1}/{num_pages_ocr})...", icon="👁️")
                page_text = ocr_pdf_page(page_image, lang=lang)

                if page_text is None: # Critical Tesseract error
                    status_placeholder.error(f"Processing Failed: {base_filename} (Tesseract not found/configured).", icon="🚨")
                    return None

                extracted_text += page_text + "\n"

            if page_count == 0:
                 st.warning(f"Warning: pdf2image did not return any pages for OCR for '{base_filename}'.", icon="⚠️")

        except pytesseract.TesseractNotFoundError:
             # Error already handled in ocr_pdf_page and returns None
             status_placeholder.error(f"Processing Failed: {base_filename} (Tesseract not found/configured).", icon="🚨")
             return None
        except Exception as e:
            # Catch potential pdf2image errors (like Poppler not found)
            if "poppler" in str(e).lower():
                 st.error(
                    "Poppler Error: Could not find Poppler. "
                    "Please install Poppler and ensure its 'bin' directory is in your system's PATH. "
                    "You might need to set the 'POPPLER_PATH' variable in the script. "
                    f"Details: {e}",
                    icon="🚨"
                 )
            else:
                 st.error(f"Error during OCR conversion/processing for '{base_filename}': {e}", icon="❌")
            # Return None as we couldn't complete OCR
            status_placeholder.error(f"Processing Failed: {base_filename} (OCR Error).", icon="❌")
            return None # Indicate failure

    # Update progress bar after processing each file
    if progress_bar:
        progress_value = (file_index + 1) / total_files
        progress_bar.progress(progress_value)

    if not extracted_text.strip():
        status_placeholder.warning(f"Completed: {base_filename} - No text could be extracted.", icon="⚠️")
        return "" # Return empty string if no text found

    status_placeholder.success(f"Completed: {base_filename} - Successfully extracted text.", icon="✅")
    return extracted_text.strip()

# --- Streamlit App UI ---

st.set_page_config(layout="wide") # Use wide layout

st.title("📄 PDF Text Extractor")
st.markdown("Upload one or more PDF files to extract text using PyPDF2 and OCR (Tesseract).")
st.markdown("*(For image-based PDFs, OCR will be automatically used, which may take longer.)*")

# File Uploader
# accept_multiple_files allows uploading more than one PDF at a time
uploaded_files = st.file_uploader(
    "Choose PDF files",
    type="pdf",
    accept_multiple_files=True,
    help="Select one or more PDF files from your computer."
)

# Language selection for OCR
# Add more languages if needed and ensure you have the corresponding tesseract language packs installed
ocr_language = st.selectbox(
    "Select OCR Language (if needed)",
    options=['eng', 'fra', 'spa', 'deu'], # English, French, Spanish, German
    index=0, # Default to English
    help="Choose the primary language in the PDFs for better OCR accuracy."
)


if uploaded_files:
    st.markdown("---")
    st.subheader(f"Processing {len(uploaded_files)} file(s)...")

    # Progress bar
    progress_bar = st.progress(0.0)
    results = {} # Dictionary to store results {filename: text_or_None}
    processed_count = 0

    # Process each uploaded file
    for i, uploaded_file in enumerate(uploaded_files):
        # Save uploaded file to a temporary location to get a stable path
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name # Get the path to the temporary file

        # Extract text using the hybrid function
        # Pass the original filename for display purposes if available
        original_filename = uploaded_file.name
        # Use original_filename in status messages, but process tmp_file_path
        extracted_text = extract_text_from_pdf_hybrid(
            tmp_file_path,
            lang=ocr_language,
            progress_bar=progress_bar,
            file_index=i,
            total_files=len(uploaded_files)
            )
        results[original_filename] = extracted_text

        # Clean up the temporary file
        try:
            os.remove(tmp_file_path)
        except Exception as e:
            st.warning(f"Could not remove temporary file {tmp_file_path}: {e}", icon="⚠️")

        # Stop processing if a critical error occurred (Tesseract/Poppler not found)
        if extracted_text is None:
            st.error("Stopping processing due to a critical error (Tesseract or Poppler not found/configured). Please check the error messages above and ensure prerequisites are installed and configured.", icon="🛑")
            break # Stop the loop

    # Display results
    st.markdown("---")
    st.subheader("Extraction Results:")

    if not results:
         st.info("No files were processed or results available.")

    for filename, text in results.items():
        with st.expander(f"📄 {filename}", expanded=False): # Show results in collapsible sections
            if text is None:
                st.error("Processing failed due to a critical error (see logs above).")
            elif text:
                st.text_area("Extracted Text", text, height=300, key=f"text_{filename}")
                # Add a download button for the extracted text
                st.download_button(
                    label="Download Text (.txt)",
                    data=text.encode('utf-8'), # Encode text to bytes
                    file_name=f"{os.path.splitext(filename)[0]}_extracted.txt",
                    mime='text/plain',
                    key=f"download_{filename}"
                )
            else:
                st.info("No text could be extracted from this file.")

    # Final progress update
    if results: # Only update if some processing happened
        progress_bar.progress(1.0) # Ensure progress bar reaches 100%

else:
    st.info("Upload PDF files using the button above to begin extraction.")

st.markdown("---")
st.markdown("Developed using Streamlit, PyPDF2, Pytesseract, and Pdf2Image.")
