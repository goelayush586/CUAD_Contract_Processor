import os

def read_all_contracts(base_path, limit=None):
    contracts = []
    count = 0
    for year_folder in os.listdir(base_path):
        folder_path = os.path.join(base_path, year_folder)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".txt"):
                    file_path = os.path.join(folder_path, file)
                    try:
                        # Read in chunks to avoid MemoryError
                        text_parts = []
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            for line in f:
                                text_parts.append(line.strip())
                        text = " ".join(text_parts)
                        contracts.append({
                            "contract_id": f"{year_folder}_{file}",
                            "text": text
                        })
                        count += 1
                        if limit and count >= limit:
                            return contracts
                    except Exception as e:
                        print(f"Error reading {file_path}: {e}")
    return contracts

# Example: Only read 50 contracts for assignment
contracts_data = read_all_contracts(
    r"C:\Users\Ayush Goel\Documents\Assignment\data", 
    limit=50
)
print(f"Total contracts loaded: {len(contracts_data)}")
