# CUAD Contract Processing Pipeline

## 📌 Objective
This project processes a subset of contracts from the CUAD dataset using a Large Language Model (LLM) to:
- Extract **Termination**, **Confidentiality**, and **Liability** clauses.
- Generate a concise **100–150 word summary** for each contract.

## 📂 Folder Structure

CUAD_Contract_Processor/
│
├── data/ # Input CUAD contracts (subset of 50)
│ ├── 2000/
│ ├── 2001/
│ └── ...
│
├── output/ # Output folder
│ └── contracts_output.csv
│
├── src/
│ ├── read_contracts.py # Reads and cleans .txt files
│ ├── main.py # Main processing pipeline
│
├── .env # Environment file containing API key (not pushed to repo)
├── .gitignore # Ignores .env and cache files
├── requirements.txt # Dependencies
└── README.md # This file


## ⚙️ Installation
1. Clone the repository:
```bash
git clone https://github.com/yourusername/CUAD_Contract_Processor.git
cd CUAD_Contract_Processor


2. Install dependencies:

pip install -r requirements.txt

3. Create a .env file in the project root:

OPENAI_API_KEY=sk-your-key-here


🚀 Running the Pipeline
  python src/main.py


The script will:

Load 50 contracts from the data folder.

Use an LLM to extract clauses and generate summaries.

Save results to output/contracts_output.csv.



Flow Diagram

flowchart TD
    A[Load Contracts] --> B[Clean & Normalize Text]
    B --> C[Send to LLM]
    C --> D[Extract Clauses & Summary]
    D --> E[Save as CSV]



