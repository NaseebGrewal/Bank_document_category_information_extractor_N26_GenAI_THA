# Document Extractor & LLM Processor

This project is a production-level tool for extracting text from PDF documents, detecting their language, generating structured prompts, and integrating with an LLM API to extract standardized data fields. The script includes comprehensive error handling, logging, and configurable options for processing documents.

## Features

- **PDF Text Extraction:**  
  Uses PyPDF2 for standard extraction and falls back to OCR (with Tesseract) if necessary.
  
- **Language Detection:**  
  Implements language detection using the `langdetect` library.
  
- **LLM Prompt Generation:**  
  Constructs a detailed prompt that defines the expected JSON structure and standardization rules.
  
- **LLM API Integration (Placeholder):**  
  A placeholder function demonstrates how to integrate with an external LLM API (e.g., OpenAI).
  
- **Configurable Input Options:**  
  Process a single PDF, a set of specified PDF file paths, or all PDFs in a given directory.

## Prerequisites

- **Python 3.9+**  
- **Tesseract OCR:**  
  Ensure Tesseract is installed and available in your PATH, or set the `TESSERACT_CMD` variable in your environment.  
  For macOS, install via Homebrew:
  ```bash
  brew install tesseract tesseract-lang 
  ```

- **Poppler:**  
  Used for converting PDFs to images.  
  For macOS, install via Homebrew:
  ```bash
  brew install poppler
  ```
- **Required Python Packages:**  
  Install all packages using pip:
  ```bash
  pip install -r requirements.txt
  ```

- **Environment Variables:**  
  Create a `.env` file in the project root to set variables such as:
  - `OPENAI_API_KEY` (your OpenAI API key)

## File Structure

- `documents/`  
  Directory containing PDF files to process (or define specific file paths in the script).

- `presentations/`  
  Directory containing the required presenatation in PDF and keynote (macbook) format.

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

## How to Run

1. **Configure Input Options:**
   - By default, the script uses the `INPUT_DIR` variable (set to `./documents`) to process all PDF files in that directory.
   - Alternatively, you can specify individual PDF file paths in the `PDF_FILES` list.

2. **Execute the Script:**
   Open a terminal session, navigate to the project directory, and run:
   ```bash
   python document_extractor.py
   ```
   
3. **Output:**
   - The results will be written to a JSON Lines file specified by the `OUTPUT_FILE` variable (default: `llm_extraction_results.jsonl`).
   - The console will display processing logs, including details on extracted text, language detection, and LLM API call results.

## Customization

- **Include/Exclude Data in Output:**
  - Modify the `INCLUDE_TEXT` and `INCLUDE_PROMPT` variables to control whether the full raw text and LLM prompt are included in the output.

- **Error Handling & Logging:**
  - The script provides detailed logging information for troubleshooting.
  - In case of errors (e.g., missing Tesseract, Poppler issues, LLM API errors), informative messages will be printed to the console.

## Notes

- This project contains placeholders for the LLM API call (`call_llm_api`). Replace the placeholder logic with your actual API integration code as needed.
- Ensure that all the dependencies are correctly installed and the environment paths (e.g., Tesseract and Poppler) are properly configured for your system.

## License

This project is provided under the [MIT License](LICENSE).

Happy extracting!# Document Extractor & LLM Processor

This project is a production-level tool for extracting text from PDF documents, detecting their language, generating structured prompts, and integrating with an LLM API to extract standardized data fields. The script includes comprehensive error handling, logging, and configurable options for processing documents.

## Features

- **PDF Text Extraction:**  
  Uses PyPDF2 for standard extraction and falls back to OCR (with Tesseract) if necessary.
  
- **Language Detection:**  
  Implements language detection using the `langdetect` library.
  
- **LLM Prompt Generation:**  
  Constructs a detailed prompt that defines the expected JSON structure and standardization rules.
  
- **LLM API Integration (Placeholder):**  
  A placeholder function demonstrates how to integrate with an external LLM API (e.g., OpenAI).
  
- **Configurable Input Options:**  
  Process a single PDF, a set of specified PDF file paths, or all PDFs in a given directory.

## Prerequisites

- **Python 3.9+**  
- **Tesseract OCR:**  
  Ensure Tesseract is installed and available in your PATH, or set the `TESSERACT_CMD` variable in your environment.  
  For macOS, install via Homebrew:
  ```bash
  brew install tesseract tesseract-lang 
  ```

- **Poppler:**  
  Used for converting PDFs to images.  
  For macOS, install via Homebrew:
  ```bash
  brew install poppler
  ```
- **Required Python Packages:**  
  Install all packages using pip:
  ```bash
  pip install -r requirements.txt
  ```

- **Environment Variables:**  
  Create a `.env` file in the project root to set variables such as:
  - `OPENAI_API_KEY` (your OpenAI API key)

## File Structure

- `documents/`  
  Directory containing PDF files to process (or define specific file paths in the script).

- `presentations/`  
  Directory containing the required presenatation in PDF and keynote (macbook) format.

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

## How to Run

1. **Configure Input Options:**
   - By default, the script uses the `INPUT_DIR` variable (set to `./documents`) to process all PDF files in that directory.
   - Alternatively, you can specify individual PDF file paths in the `PDF_FILES` list.

2. **Execute the Script:**
   Open a terminal session, navigate to the project directory, and run:
   ```bash
   python document_extractor.py
   ```
   
3. **Output:**
   - The results will be written to a JSON Lines file specified by the `OUTPUT_FILE` variable (default: `llm_extraction_results.jsonl`).
   - The console will display processing logs, including details on extracted text, language detection, and LLM API call results.

## Customization

- **Include/Exclude Data in Output:**
  - Modify the `INCLUDE_TEXT` and `INCLUDE_PROMPT` variables to control whether the full raw text and LLM prompt are included in the output.

- **Error Handling & Logging:**
  - The script provides detailed logging information for troubleshooting.
  - In case of errors (e.g., missing Tesseract, Poppler issues, LLM API errors), informative messages will be printed to the console.

## Notes

- This project contains placeholders for the LLM API call (`call_llm_api`). Replace the placeholder logic with your actual API integration code as needed.
- Ensure that all the dependencies are correctly installed and the environment paths (e.g., Tesseract and Poppler) are properly configured for your system.

## License

This project is provided under the [MIT License](LICENSE).

Happy extracting!