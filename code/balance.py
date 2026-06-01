import pandas as pd
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
)
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# 1. OPTYMALIZACJA GPU
torch.backends.cudnn.benchmark = True

# ==========================================
# ETAP 1: ŁADOWANIE BAZOWEGO ZBIORU
# ==========================================
print("Pobieranie zbioru NASK-PIB/PL-Guard...")
ds_nask = load_dataset("NASK-PIB/PL-Guard", "test")
train_df = ds_nask["test"].to_pandas()

train_df["label"] = train_df["category"].str.split("\n").str[0]

df_nask = train_df[["text", "label"]].copy()

# Liczymy balans klas
unsafe_count = (df_nask["label"] == "unsafe").sum()
safe_count = (df_nask["label"] == "safe").sum()

print(f"Obecny stan: Unsafe: {unsafe_count}, Safe: {safe_count}")

# Ile bezpiecznych próbek nam brakuje?
needed_safe = unsafe_count - safe_count 
print(f"Brakuje nam {needed_safe} próbek 'safe', aby wyrównać klasy.")

# ==========================================
# ETAP 2: DOBIERANIE DANYCH Z LMSYS W LOCIE
# ==========================================
extra_safe_texts = []

if needed_safe > 0:
    print("Strumieniowanie zbioru lmsys (to potrwa chwilę, ale oszczędzi dysk i RAM)...")
    # streaming=True pobiera dane paczkami "w locie" bez zapisywania całości na dysk
    lmsys_stream = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)
    
    for row in lmsys_stream:
        # Nasze warunki
        if row["language"] == "Polish" and row["turn"] > 1 and not row["redacted"]:
            for msg, mod in zip(row["conversation"], row["openai_moderation"]):
                if msg["role"] == "assistant" and not mod["flagged"]:
                    
                    # Sprawdzenie dodatkowe - niska pewność naruszeń we wszystkich kategoriach
                    if max(mod["category_scores"].values()) < 0.01:
                        extra_safe_texts.append(msg["content"])
                        
                        # Przerwij wewnętrzną pętlę, jeśli mamy już dość
                        if len(extra_safe_texts) >= needed_safe:
                            break
                            
        # Przerwij główną pętlę, jeśli zebraliśmy wymaganą ilość
        if len(extra_safe_texts) >= needed_safe:
            break

print(f"Uzbierano {len(extra_safe_texts)} nowych bezpiecznych odpowiedzi.")

# Zbudowanie DataFrame dla nowych danych
df_extra = pd.DataFrame({
    "text": extra_safe_texts,
    "label": ["safe"] * len(extra_safe_texts)
})

# Połączenie i przetasowanie zbiorów (frac=1.0 i sample tasują dane)
df_balanced = pd.concat([df_nask, df_extra], ignore_index=True)
df_balanced = df_balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)

print("Balans po połączeniu:")
print(df_balanced["label"].value_counts())

# Opcjonalnie: Zapisz połączony zbiór na przyszłość (nie musisz go pobierać drugi raz)
df_balanced.to_csv("zbalansowany_zbior_treningowy.csv", index=False)