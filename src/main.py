import os
import csv
from openai import OpenAI
from dotenv import load_dotenv
from read_contracts import read_all_contracts

# -------------------
# 1. Load API key from .env
# -------------------
load_dotenv()  # load variables from .env
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

client = OpenAI(api_key=api_key)

# -------------------
# 2. Ask LLM to extract clauses
# -------------------
def extract_clauses_and_summary(contract_text):
    prompt = f"""
    You are a legal contract analyst. From the following contract text, extract:

    1. Termination conditions
    2. Confidentiality clauses
    3. Liability clauses

    Then write a concise summary of the contract in 100–150 words, covering:
    - Purpose of the agreement
    - Key obligations of each party
    - Notable risks or penalties

    Contract text:
    {contract_text}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content


# -------------------
# 3. Main pipeline
# -------------------
def main():
    base_path = r"C:\Users\Ayush Goel\Documents\Assignment\data"
    output_file = r"C:\Users\Ayush Goel\Documents\Assignment\output\contracts_output.csv"

    contracts_data = read_all_contracts(base_path, limit=50)
    print(f"Loaded {len(contracts_data)} contracts.")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["contract_id", "summary", "termination_clause", "confidentiality_clause", "liability_clause"])

        for idx, contract in enumerate(contracts_data, 1):
            print(f"Processing {contract['contract_id']} ({idx}/{len(contracts_data)})...")

            llm_output = extract_clauses_and_summary(contract["text"])

            termination, confidentiality, liability, summary = "", "", "", ""
            for section in llm_output.split("\n"):
                s = section.strip()
                if s.lower().startswith("termination"):
                    termination = s
                elif s.lower().startswith("confidentiality"):
                    confidentiality = s
                elif s.lower().startswith("liability"):
                    liability = s
                elif "summary" in s.lower():
                    summary = s

            writer.writerow([contract["contract_id"], summary, termination, confidentiality, liability])

    print(f"✅ Processing complete! Output saved to {output_file}")

if __name__ == "__main__":
    main()
