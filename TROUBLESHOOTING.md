### Problem 27: Git Staging Failed Due to Missing File

**Error message:**

    fatal: pathspec 'TROUBLESHOOTING.md' did not match any files

**Problem:** The Git staging command referenced a file that did not exist in the project directory.

**Root cause:** The troubleshooting documentation file had not been created or was not saved under the expected filename.

**Solution:** Create the missing file and verify that all referenced files exist before executing the staging command again.

**Status:** Awaiting verification.

**Lesson learned:** Always verify filenames and check `git status` after staging files and before committing.

---

## Day 7 — Testing, Error Handling and Security

### Problem 29: Lack of Automated Testing

**Issue:**
The RAG pipeline previously depended on manual testing.

**Solution:**
Created `test_pipeline.py` using Python's unittest
framework to verify retrieval, metadata and unsupported
question handling.

**Result:**
All three automated tests passed.

### Problem 30: Duplicate Gemini Initialization

**Issue:**
The Gemini client was initialized twice, bypassing
the conditional API key validation.

**Solution:**
Removed duplicate initialization and added API key
validation before answer generation.

**Result:**
The simulated missing API key test returned a clear
configuration message without crashing.

### Problem 31: Missing or Empty PDF Folder

**Issue:**
The PDF loader did not explicitly distinguish missing
folders, empty folders and unreadable PDF documents.

**Solution:**
Added validation in `load.py` and exception handling
in `store.py`.

**Result:**
The missing-folder test displayed a clear setup error.
Normal extraction successfully processed 16 pages.

Empty-folder and unreadable-PDF validation were
implemented but not independently tested.

### Problem 32: Missing Vector Database

**Potential issue:**
Streamlit could fail during backend initialization
when the vector database was unavailable.

**Solution:**
Added startup validation before importing the
RAG backend.

**Status:**
Implemented. Normal Streamlit functionality verified.

### Problem 33: Missing Environment Configuration Template

**Issue:**
New users did not have an example environment file
for configuring their Gemini API key.

**Solution:**
Created `.env.example` with a placeholder API key.

Updated `.gitignore` to protect private credentials
while allowing the example file to be tracked.

### Problem 34: Hugging Face Authentication Warning

**Warning:**
Unauthenticated requests to the Hugging Face Hub.

**Explanation:**
The embedding model can be accessed without an
authentication token, subject to rate limits.

**Result:**
The model loaded successfully and all 67 vectors
were stored. No immediate fix was required.

### Problem 35: Potential Exposure of Backup Files

**Potential issue:**
Temporary database and environment backup files
could accidentally be committed to GitHub.

**Solution:**
Updated `.gitignore` with additional backup and
environment file protection rules.

**Result:**
Git verification confirmed that the checked private
paths were ignored and not currently tracked.

---

## Day 7 Final Test Results

| Test | Result |
|---|---|
| PDF extraction | Passed |
| Missing PDF folder | Passed |
| Missing API client simulation | Passed |
| Vector indexing | Passed |
| Retrieval of three chunks | Passed |
| Source metadata validation | Passed |
| Off-topic question refusal | Passed |
| Streamlit normal question | Passed |
| Streamlit off-topic question | Passed |
| Streamlit empty question | Passed |
| Git security verification | Passed |
