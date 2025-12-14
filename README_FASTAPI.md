# PDF Extractor & LLM Processor API

This project provides an API and CLI tool for extracting text from PDF files, detecting their language, generating a prompt for a Language Model (LLM), and processing the text via an LLM API (placeholder). The solution is built with FastAPI and supports both web uploads and a command-line interface.

## Features

- **PDF Text Extraction:**  
  Uses PyPDF2 for text extraction and switches to OCR (using Tesseract via pytesseract) if the extracted text is insufficient.
  
- **Language Detection:**  
  Detects the language of the extracted text with the `langdetect` library.

- **LLM Prompt Generation:**  
  Generates a detailed prompt based on the extracted text and standardization rules for various document types.

- **LLM API Integration (Placeholder):**  
  Contains a placeholder function to demonstrate how to integrate with an LLM API (e.g., OpenAI). Replace this with your actual API call logic.

- **FastAPI Web Endpoint:**  
  Includes an upload endpoint (`/extract/`) where users can upload one or more PDFs for processing. A simple HTML form is also provided.

- **CLI Fallback:**  
  Supports processing PDF files from the command line with output in JSON Lines format.

## Prerequisites

- **Python 3.9+**

- **Tesseract OCR:**  
  Ensure Tesseract is installed and available in your PATH. To install on macOS:
  ```bash
  brew install tesseract
  ```

- **Poppler:**  
  Required by pdf2image for PDF-to-image conversion. On macOS:
  ```bash
  brew install poppler
  ```

- **Required Python Packages:**  
  Install all dependencies using:
  ```bash
  pip install -r requirements.txt
  ```

- **Environment Variables:**  
  Create a `.env` file in the project root to set the following (if needed):
  - `TESSERACT_CMD` (optional, path to the Tesseract executable)
  - `POPPLER_PATH` (optional, path to the Poppler binaries)
  - `OPENAI_API_KEY` (your API key for LLM access)

## File Structure

- `documents/`  
  Directory containing PDF files to process (or define specific file paths in the script).

- `presentations/`  
  Directory containing the required presenatation in PDF, and keynote (macbook) format.

- `.env`  
  - `OPENAI_API_KEY` (your OpenAI API key)
  (Optional) File for environment variable configuration.

- `document_extractor_api.py`  
  Main Python script containing the FastAPI application, extraction logic, LLM prompt generation, and CLI fallback.

- `document_extractor.ipynb`  
  Jupyter notebook mentioning step by step execution of all the steps involved in text extraction and file structure retrieval.

- `document_extractor.py`  
  Main script that performs text extraction, language detection, prompt generation, and LLM API call.

- `documents/`  
  Directory containing PDF files to process (or define specific file paths in the script).

- `extraction-fields.json`  
  Json file explaining all the fields required for the extraction.

- `field_descriptions.csv`  
  csv file describing all json fields for extraction.

- `GenAI Take Home Assignment.pdf`  
  pdf File explaining the problem statement and requirements for the project completion. 

- `requirements.txt`  
  File containing all the requried libraries needed to run the python code files.

## Running the API Server

To run the FastAPI web server with Uvicorn, execute the following command in your terminal:
```bash
uvicorn document_extractor_api:app --reload
```
This will start the server on http://127.0.0.1:8000/extract.

### API Endpoints

- **GET /extract/**  
  Opens a simple HTML form that allows you to upload one or more PDF files.

- **POST /extract/**  
  Accepts one or more PDF files (via form-data) and returns a JSON response containing the processing results.

## Running via the Command-Line Interface (CLI)

The script includes a CLI fallback for processing local PDF files directly. To use it, run:
```bash
python document_extractor_api.py path/to/file1.pdf path/to/file2.pdf --output results.jsonl
```
- Replace `path/to/file1.pdf` and `path/to/file2.pdf` with your PDF file paths.
- The output will be saved in JSON Lines format to `results.jsonl` (or the filename you specify with the `--output` flag).

## Customization & Error Handling

- **LLM API Call:**  
  The `call_llm_api` function is a placeholder. Update its implementation with your actual integration logic as required.

- **Logging & Debugging:**  
  The application prints detailed logs to the console during processing, including warnings and error messages. Ensure that Tesseract, Poppler, and network access to your LLM API are correctly configured for smooth operation.

## License

This project is licensed under the [MIT License](LICENSE).

---

Enjoy extracting and processing your PDFs with ease!