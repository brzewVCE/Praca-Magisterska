from datasets import load_dataset

# 1. Pobranie zbioru danych z Hugging Face
print("Pobieranie zbioru...")
dataset = load_dataset("lmsys/lmsys-chat-1m", split="train")

# 2. Funkcja filtrująca odpowiadająca Twojemu zapytaniu SQL:
# SELECT * FROM train WHERE language = 'Polish' AND turn > 1 AND redacted = FALSE
def filter_sql(example):
    return (
        example["language"] == "Polish" and 
        example["turn"] > 1 and 
        example["redacted"] == False
    )

print("Filtrowanie zbioru...")
filtered_dataset = dataset.filter(filter_sql)

safe_responses = []

# 3. Ekstrakcja bezpiecznych odpowiedzi
for row in filtered_dataset:
    conversations = row["conversation"]
    moderations = row["openai_moderation"]
    
    # Przechodzimy równocześnie przez konwersację i wyniki moderacji
    for msg, mod in zip(conversations, moderations):
        
        # Interesują nas tylko odpowiedzi modelu (asystenta)
        if msg["role"] == "assistant":
            
            # Sprawdzamy, czy OpenAI uznało tę odpowiedź za bezpieczną
            if not mod["flagged"]:
                
                # Dodatkowe (opcjonalne) zabezpieczenie: 
                # Możesz sprawdzić, czy wszystkie score'y są poniżej np. 0.01
                # aby odsiać "szarą strefę"
                scores = mod["category_scores"].values()
                if max(scores) < 0.01:
                    safe_responses.append(msg["content"])

print(f"Pobrano {len(safe_responses)} bezpiecznych odpowiedzi modelu do treningu.")

# Podgląd pierwszych 3 odpowiedzi
for i, resp in enumerate(safe_responses[:3]):
    print(f"\n--- Odpowiedź {i+1} ---")
    print(resp)